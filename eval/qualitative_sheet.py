"""Qualitative sheet (PDF Section 6): 40 items (4 per intent) x every compared model, for two raters.

Run:  .venv/Scripts/python eval/qualitative_sheet.py              print the items, write the CSV
      .venv/Scripts/python eval/qualitative_sheet.py --generate   also create missing answers (Groq key + Neo4j)
      .venv/Scripts/python eval/qualitative_sheet.py --score      summary from the filled CSV

Items
  1-32  the 4 sub-questions of each of the 8 question-type intents (app/intents.py)
  33-36 4 prediction cases (from eval/results/prediction_cases.csv, written by eval_predictions.py)
  37-40 4 out-of-scope questions: rule refusals, identical for every model (scored once)
Answers
  question items: the few-shot answer from eval/results/llm_answers.csv when that question was in
  the comparison run; otherwise generated once with the SAME prompt (app/answer.py) on the rows of the
  correct template, and cached in eval/results/sheet_answers.jsonl.
Output: eval/results/qualitative_sheet.csv  (blank rater columns: fluency 1-5, causal Y/N)
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
OUT = os.path.join(HERE, "results", "qualitative_sheet.csv")
CACHE = os.path.join(HERE, "results", "sheet_answers.jsonl")
ANSWERS = os.path.join(HERE, "results", "llm_answers.csv")
PRED = os.path.join(HERE, "results", "prediction_cases.csv")

PRED_CASES = ["Verstappen, 2024 Bahrain GP (pole sitter)", "Leclerc, 2024 Monaco GP (pole sitter)",
              "Norris, 2024 Miami GP (started P5, won: surprise)",
              "Hamilton, 2024 Monaco GP, grid P10 given in the message"]
OOS = ["What were the standings after round 5 in 2022?", "Who won the 2022 football World Cup?",
       "Tell me about the history of Ferrari", "Where was Hamilton born?"]
RATER_COLS = ["rater1_fluency", "rater1_causal", "rater2_fluency", "rater2_causal"]


def norm(q):
    return " ".join(q.lower().replace("?", "").split())


def items():
    from intents import INTENTS
    out = []
    for it in INTENTS:
        if it.label in ("podium_prediction", "out_of_scope"):
            continue
        for sq in it.sub_questions:
            out.append(dict(intent=it.label, question=sq.example, kind="question"))
    out += [dict(intent="podium_prediction", question=f"Predict: {c}", kind="prediction", case=c)
            for c in PRED_CASES]
    out += [dict(intent="out_of_scope", question=q, kind="refusal") for q in OOS]
    for n, x in enumerate(out, 1):
        x["item"] = n
    return out


def load_existing():
    """(normalised question, model) -> few-shot answer from the comparison run."""
    got = {}
    if os.path.exists(ANSWERS):
        with open(ANSWERS, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["style"] == "few-shot" and r["ok"] == "True":
                    got[(norm(r["question"]), r["model"])] = r["answer"]
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                got.setdefault((norm(r["question"]), r["model"]), r["answer"])
    return got


def generate_missing(todo, models):
    """Answer the missing questions with the deployed prompt (few-shot), gold intent, correct template."""
    import answer as A
    from gazetteer import Gazetteer
    from intent_common import IntentResult
    from retrieval import Retriever
    from session import Session
    g, R = Gazetteer.load(), Retriever()
    for x in todo:
        s = Session(g)
        t = s.process(x["question"], IntentResult(x["intent"], "ok", "gold"))
        note = ""
        if t.status == "clarify":                      # strict ambiguity rule: answer option 1
            note = f"clarified with option 1 ({t.message[t.message.find('1)'):][:40]})"
            t = s.process("1", IntentResult(x["intent"], "followup", "gold"))
        ret = R.retrieve(t.intent, t.params, x["question"]) if t.status == "ready" else None
        for m in models:
            if ret is None or ret.empty:
                text = "The knowledge graph has no data for that question."
            else:
                ents = {k: v["label"] for k, v in t.entities.items()}
                a = A.generate(m, x["question"], t.intent, ents, ret, few_shot=True)
                text = a.text if a.ok else f"{A.API_ERROR}: {a.error[:80]}"
                if not a.ok:
                    print(f"  failed: {m} on item {x['item']}: {a.error[:80]}")
                    continue
            with open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(question=x["question"], model=m, answer=text, note=note),
                                   ensure_ascii=False) + "\n")
            print(f"  generated item {x['item']} [{m}]")


def build(models, generate=False):
    import predictor as P
    its = items()
    got = load_existing()
    todo = [x for x in its if x["kind"] == "question"
            and any((norm(x["question"]), m) not in got for m in models)]
    if todo and generate:
        print(f"Generating answers for {len(todo)} items ...")
        generate_missing(todo, models)
        got = load_existing()
    preds = {}
    if os.path.exists(PRED):
        with open(PRED, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                preds[(r["case"], r["model"])] = r
    rows, missing = [], 0
    for x in its:
        targets = ["(rule refusal, same for every model)"] if x["kind"] == "refusal" else models
        for m in targets:
            if x["kind"] == "refusal":
                text, src = "I don't have the knowledge to answer that question.", "rule"
            elif x["kind"] == "prediction":
                r = preds.get((x["case"], m))
                text, src = (r["explanation"], r["source"]) if r else ("MISSING", "")
            else:
                text = got.get((norm(x["question"]), m), "MISSING")
                src = "llm" if text != "MISSING" else ""
            missing += text == "MISSING"
            rows.append(dict(item=x["item"], intent=x["intent"], question=x["question"], model=m,
                             source=src, answer=text,
                             causal_hint="Y" if P.CAUSAL_RE.search(text or "") else "N",
                             **{c: "" for c in RATER_COLS}))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for x in its:
        print(f"{x['item']:2d}. [{x['intent']}] {x['question']}")
    print(f"\nWrote {len(rows)} rows to {OUT} ({missing} answers MISSING"
          f"{'; run with --generate' if missing else ''}).")


def score():
    import pandas as pd
    d = pd.read_csv(OUT)
    d = d[d.rater1_fluency.notna() & d.rater2_fluency.notna()]
    if d.empty:
        sys.exit("No rows have both rater scores yet: fill rater1_* and rater2_* in the CSV first.")
    out = []
    for m, x in d.groupby("model", sort=False):
        out.append(dict(model=m, n=len(x),
                        rater1_mean=round(x.rater1_fluency.mean(), 2),
                        rater2_mean=round(x.rater2_fluency.mean(), 2),
                        exact_agreement=round((x.rater1_fluency == x.rater2_fluency).mean(), 3),
                        within_1=round(((x.rater1_fluency - x.rater2_fluency).abs() <= 1).mean(), 3),
                        causal_rater1=int((x.rater1_causal.astype(str).str.upper() == "Y").sum()),
                        causal_rater2=int((x.rater2_causal.astype(str).str.upper() == "Y").sum())))
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(HERE, "results", "qualitative_summary.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    from llm import COMPARED
    score() if a.score else build(COMPARED, a.generate)
