"""Step 5 evaluation: compare LLMs and zero-shot vs few-shot on the same prompts and rows.

Run:  .venv/Scripts/python eval/eval_llm.py                 (all COMPARED models)
      .venv/Scripts/python eval/eval_llm.py --models llama-3.1-8b-instant qwen/qwen3-32b
      .venv/Scripts/python eval/eval_llm.py --tag v2          (label a prompt version, before/after)

1. GOLD: every item of eval/qa_testset.csv is run with its gold intent -> the correct template's
   rows are the gold facts (PDF 6: "the results returned by the correct template at evaluation time").
2. PIPELINE: the same conversation with the deployed classifier -> status / template compared with
   gold; failures are grouped by stage (intent, entity, query) for the error analysis.
3. LLM: for answerable items, every model x {zero-shot, few-shot} gets the SAME gold context.
   A 'fallback (direct reading)' row is the no-LLM baseline.
Metrics: correctness (all key gold values appear in the answer), faithfulness (no number or
driver / team name outside the context), out-of-scope refusal (pipeline), mean latency, tokens.
Outputs in eval/results/: llm_answers.csv, llm_summary.csv, pipeline_results.csv.
Answers are cached in eval/results/llm_cache.jsonl (key: item, model, style, prompt version).
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))

import answer as A                                    # noqa: E402
from gazetteer import COMMON_WORDS, Gazetteer         # noqa: E402
from intent_classifier import load_classifier         # noqa: E402
from intent_common import FOLLOWUP, OK, IntentResult  # noqa: E402
from llm import COMPARED, LLMError, api_key           # noqa: E402
from retrieval import Retriever                       # noqa: E402
from session import Session                           # noqa: E402

OUT = os.path.join(HERE, "results")
CACHE = os.path.join(OUT, "llm_cache.jsonl")
FOLLOW_CATS = {"followup", "followup_after_oos", "clarify_reply"}


# ------------------------------------------------------------------ text helpers
def plain(s) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


NUMBER_WORDS = {1: ["one", "once"], 2: ["two", "twice"], 3: ["three"], 4: ["four"], 5: ["five"],
                6: ["six"], 7: ["seven"], 8: ["eight"], 9: ["nine"], 10: ["ten"], 11: ["eleven"],
                12: ["twelve"], 13: ["thirteen"], 14: ["fourteen"], 15: ["fifteen"], 16: ["sixteen"],
                17: ["seventeen"], 18: ["eighteen"], 19: ["nineteen"], 20: ["twenty"]}


def norm_answer(text) -> str:
    """Metric fix: '1 566' / '1,566' (thin or normal space) -> '1566'; '83.1 %' -> '83.1%'."""
    t = str(text).replace(" ", " ").replace(" ", " ")
    t = re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", t)
    return re.sub(r"(?<=\d) +%", "%", t)


def number_forms(v) -> set:
    """291.0 -> {'291', '291.0'}; 0.656 -> {'0.656', '65.6%', '66%', ...}."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return set()
    out = {f"{v:g}", str(v)}
    if float(v).is_integer():
        out |= {str(int(v)), f"{int(v):,}"}
    else:
        out |= {f"{v:.1f}", f"{v:.2f}"}
    if 0 < v < 1:
        p = v * 100
        out |= {f"{p:.1f}%", f"{p:.0f}%", f"{p:g}%", f"{p:.1f} %", f"{p:.0f} percent", f"{p:.1f} percent"}
    return out


def has_number(text, v) -> bool:
    text = norm_answer(text)
    if isinstance(v, (int, float)) and float(v).is_integer() and int(v) in NUMBER_WORDS:
        if any(re.search("(?<![a-z])" + w + "(?![a-z])", text.lower()) for w in NUMBER_WORDS[int(v)]):
            return True
    return any(re.search(r"(?<![\d.])" + re.escape(f) + r"(?![\d])", text) for f in number_forms(v))


def has_name(text, name) -> bool:
    t, n = plain(text), plain(name)
    if n in t:
        return True
    last = n.split()[-1] if n.split() else n
    return len(last) >= 4 and re.search(rf"\b{re.escape(last)}\b", t) is not None


def has_value(text, v) -> bool:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return has_number(text, v)
    if isinstance(v, str):
        if re.fullmatch(r"[\d:.]+", v):                     # lap / pit times '1:21.046', '27.123'
            return v in text
        return has_name(text, v)
    return True


def key_values(rows, key_columns) -> list:
    vals = []
    for col in [c for c in key_columns.split("|") if c]:
        if col.endswith("*"):
            vals += [r.get(col[:-1]) for r in rows[:10]]
        elif rows:
            vals.append(rows[0].get(col))
    return [v for v in vals if v not in (None, "", [])]


def correctness(text, rows, key_columns) -> bool:
    vals = key_values(rows, key_columns)
    return bool(vals) and all(has_value(text, v) for v in vals)


# ------------------------------------------------------------------ faithfulness
def _flatten(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _flatten(v)
    elif isinstance(x, list):
        for v in x:
            yield from _flatten(v)
    else:
        yield x


NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(%|percent)?")


def faithfulness(text, question, entities, retrieval, names) -> tuple[bool, list]:
    """Unsupported = a number or a known driver / team name that is not in the context."""
    ctx_vals = list(_flatten(retrieval.rows)) + [len(retrieval.rows)]
    scope = retrieval.scope or "Formula 1 World Championship data, 1950-2024."   # as in the prompt
    ctx_text = plain(" ".join(map(str, [question, json.dumps(entities, ensure_ascii=False),
                                        retrieval.description, scope,
                                        json.dumps(retrieval.rows, ensure_ascii=False)])))
    allowed = set()
    for v in ctx_vals:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            allowed.add(round(float(v), 3))
            if 0 < v < 1:
                allowed |= {round(v * 100, 1), round(v * 100)}
            allowed.add(round(float(v), 1))
            allowed.add(float(round(v)))
        elif isinstance(v, str):
            for m in re.findall(r"\d+(?:\.\d+)?", v):
                allowed.add(round(float(m), 3))
    for m in re.findall(r"\d+(?:\.\d+)?", ctx_text):
        allowed.add(round(float(m), 3))
    bad = []
    text = norm_answer(text)
    for m in NUM_RE.finditer(text):
        num = float(m.group(1).replace(",", ""))
        if round(num, 3) not in allowed and round(num, 1) not in allowed:
            bad.append(m.group(0).strip())
    t = plain(text)
    for n in names:
        if re.search(rf"\b{re.escape(n)}\b", t) and n not in ctx_text:
            bad.append(n)
    return not bad, bad


def known_names(g: Gazetteer) -> set:
    names = set()
    for d in g.drivers.values():
        s = plain(d["surname"])
        if len(s) >= 5 and s not in COMMON_WORDS and (d.get("entries") or 0) >= 30:
            names.add(s)
    for c in g.constructors.values():
        n = plain(c["name"])
        if len(n) >= 5 and n not in COMMON_WORDS and (c.get("entries") or 0) >= 50:
            names.add(n)
    return names


# ------------------------------------------------------------------ runs
def load_items():
    with open(os.path.join(HERE, "qa_testset.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_conversations(items, g, retriever, classifier=None):
    """Run each conversation; classifier=None -> gold intents.
    Returns {id: (turn, retrieval, previous)}. Like the app (assistant.py), a follow-up or an answer
    to a clarifying question is routed and answered together with the question it continues."""
    out, sessions, anchors, asked = {}, {}, {}, {}
    for it in items:
        s = sessions.setdefault(it["conv"], Session(g, classifier=classifier))
        if classifier is None:
            st = FOLLOWUP if it["category"] in FOLLOW_CATS else OK
            label = it["gold_intent"]
            t = s.process(it["question"], IntentResult(label, "out_of_scope" if label == "out_of_scope"
                                                       else st, "gold"))
        else:
            t = s.process(it["question"])
        ret, prev = None, None
        if t.status == "clarify" and t.intent_status != "clarified":
            asked[it["conv"]] = it["question"]
        if t.status == "ready":
            if t.intent_status == "clarified" and asked.get(it["conv"]):
                prev = anchors[it["conv"]] = asked.pop(it["conv"])
            elif t.intent_status == "followup" and anchors.get(it["conv"]):
                prev = anchors[it["conv"]]
            else:
                anchors[it["conv"]] = it["question"]
            if t.intent != "podium_prediction":
                route = f"{prev} {it['question']}" if prev else it["question"]
                ret = retriever.retrieve(t.intent, t.params, route)
        out[it["id"]] = (t, ret, prev)
    return out


def status_of(t, ret):
    if t.status != "ready":
        return t.status
    if ret is None or ret.empty:
        return "no_data"
    return "answer"


def prompt_version(few_shot):
    h = hashlib.sha1((A.PERSONA + A.TASK + (json.dumps(A.FEW_SHOT) if few_shot else "")).encode())
    return h.hexdigest()[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=COMPARED)
    ap.add_argument("--tag", default="v1", help="label for this prompt version (before/after)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    g = Gazetteer.load()
    retriever = Retriever()
    items = load_items()
    names = known_names(g)

    # 1. gold
    gold = run_conversations(items, g, retriever)
    # 2. deployed pipeline
    system = run_conversations(items, g, retriever, classifier=load_classifier())
    prow = []
    for it in items:
        gt, gr, _ = gold[it["id"]]
        st, sr, _ = system[it["id"]]
        g_status, s_status = status_of(gt, gr), status_of(st, sr)
        stage = ""
        if g_status != it["gold_status"]:
            stage = "GOLD MISMATCH (test item or template)"
        elif st.intent != gt.intent and not (it["gold_status"] == "out_of_scope" and s_status == "out_of_scope"):
            stage = "intent"
        elif s_status != g_status:
            stage = "entity" if st.status in ("clarify", "rephrase") or st.params != gt.params else "query"
        elif sr and gr and (sr.template_id != gr.template_id or sr.params != gr.params):
            stage = "entity" if st.params != gt.params else "query"
        prow.append(dict(id=it["id"], conv=it["conv"], question=it["question"], category=it["category"],
                         gold_intent=it["gold_intent"], system_intent=st.intent, gold_status=g_status,
                         system_status=s_status, gold_template=gr.template_id if gr else "",
                         system_template=sr.template_id if sr else "", error_stage=stage))
    with open(os.path.join(OUT, "pipeline_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=prow[0].keys())
        w.writeheader()
        w.writerows(prow)
    oos = [p for p in prow if p["gold_status"] == "out_of_scope"]
    print(f"Pipeline on {len(prow)} items: {sum(not p['error_stage'] for p in prow)} fully correct; "
          f"out-of-scope refusal {sum(p['system_status'] == 'out_of_scope' for p in oos)}/{len(oos)}")
    for p in prow:
        if p["error_stage"]:
            print(f"  [{p['id']}] {p['error_stage']:8s} {p['question'][:60]}  "
                  f"(gold {p['gold_status']}/{p['gold_template']}, system {p['system_status']}/{p['system_template']})")

    # 3. LLM comparison on the gold context
    answerable = [it for it in items if status_of(*gold[it["id"]][:2]) == "answer" and it["key_columns"]]
    print(f"\nLLM comparison on {len(answerable)} answerable items; models: {args.models}; key: {bool(api_key())}")
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                cache[r["key"]] = r
    rows_out = []
    for it in answerable:
        t, ret, prev = gold[it["id"]]
        entities = {k: v["label"] for k, v in t.entities.items()}
        fb = A.fallback_answer(ret)
        ok_f, bad_f = faithfulness(fb, it["question"], entities, ret, names)
        rows_out.append(dict(id=it["id"], question=it["question"], model="fallback (direct reading)",
                             style="-", ok=True, answer=fb, correct=correctness(fb, ret.rows, it["key_columns"]),
                             faithful=ok_f, unsupported="; ".join(bad_f), latency_ms=0,
                             prompt_tokens=0, completion_tokens=0, tag=args.tag))
        for model in args.models:
            for few in (False, True):
                key = f"{it['id']}|{model}|{'few' if few else 'zero'}|{prompt_version(few)}"
                if prev:      # the follow-up context is part of the prompt
                    key += "|f" + hashlib.sha1(prev.encode()).hexdigest()[:6]
                if key in cache and cache[key]["ok"]:
                    c = cache[key]
                else:
                    a = A.generate(model, it["question"], t.intent, entities, ret, few_shot=few, previous=prev)
                    c = dict(key=key, ok=a.ok, text=a.text, error=a.error, latency_ms=a.latency_ms,
                             prompt_tokens=a.prompt_tokens, completion_tokens=a.completion_tokens)
                    if a.ok:
                        with open(CACHE, "a", encoding="utf-8") as f:
                            f.write(json.dumps(c, ensure_ascii=False) + "\n")
                        time.sleep(0.3)
                ok_f, bad_f = faithfulness(c["text"], it["question"], entities, ret, names) if c["ok"] else (None, [])
                rows_out.append(dict(id=it["id"], question=it["question"], model=model,
                                     style="few-shot" if few else "zero-shot", ok=c["ok"],
                                     answer=c["text"] if c["ok"] else f"{A.API_ERROR}: {c['error'][:80]}",
                                     correct=correctness(c["text"], ret.rows, it["key_columns"]) if c["ok"] else None,
                                     faithful=ok_f, unsupported="; ".join(bad_f),
                                     latency_ms=round(c["latency_ms"] or 0, 1),
                                     prompt_tokens=c["prompt_tokens"], completion_tokens=c["completion_tokens"],
                                     tag=args.tag))
    with open(os.path.join(OUT, "llm_answers.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows_out[0].keys())
        w.writeheader()
        w.writerows(rows_out)

    # summary
    import pandas as pd
    d = pd.DataFrame(rows_out)
    oos_rate = sum(p["system_status"] == "out_of_scope" for p in oos) / max(len(oos), 1)
    summ = []
    for (model, style), x in d.groupby(["model", "style"], sort=False):
        ok = x[x.ok == True]                                   # noqa: E712
        summ.append(dict(model=model, style=style, n=len(x), api_ok=len(ok),
                         correctness=round(ok.correct.mean(), 3) if len(ok) else None,
                         faithfulness=round(ok.faithful.astype(float).mean(), 3) if len(ok) else None,
                         out_of_scope_refusal=round(oos_rate, 3),
                         explanation_fidelity="Section 4",
                         mean_latency_ms=round(ok.latency_ms.mean(), 1) if len(ok) else None,
                         mean_prompt_tokens=round(ok.prompt_tokens.astype(float).mean(), 1) if len(ok) else None,
                         mean_completion_tokens=round(ok.completion_tokens.astype(float).mean(), 1) if len(ok) else None,
                         tag=args.tag))
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT, f"llm_summary_{args.tag}.csv"), index=False)
    print("\n" + s.drop(columns=["tag", "explanation_fidelity"]).to_string(index=False))
    if not api_key():
        print("\nNo GROQ_API_KEY: only the fallback baseline was scored. Add the key to .env and rerun.")


if __name__ == "__main__":
    main()
