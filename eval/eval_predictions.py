"""Step 6 evaluation: driver-and-race explanation cases (PDF 6: at least 5, with one predicted
podium and one predicted non-podium).

Run:  .venv/Scripts/python eval/eval_predictions.py
      .venv/Scripts/python eval/eval_predictions.py --models openai/gpt-oss-120b

For every case: prefill from the Milestone 1 feature table (as the chat does) -> saved model ->
live SHAP -> pre-race graph facts -> one explanation per model (same context for every model).
Metrics per explanation:
  guard_ok        no causal wording and no number outside the context (after the one retry)
  causal_flag     causal wording in the FIRST LLM text (before the guard's retry)
  fidelity_top3   share of the 3 largest |SHAP| features that the explanation mentions
  latency, tokens
Outputs: eval/results/prediction_cases.csv
"""
import argparse
import csv
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))

import predictor as P                      # noqa: E402
from llm import COMPARED                   # noqa: E402

OUT = os.path.join(HERE, "results", "prediction_cases.csv")

# (driverId, raceId, note). Chosen to cover a predicted podium, a predicted non-podium,
# a surprise result, a back-marker and a grid given in the message.
CASES = [
    (830, 1121, None, "Verstappen, 2024 Bahrain GP (pole sitter)"),
    (844, 1128, None, "Leclerc, 2024 Monaco GP (pole sitter)"),
    (846, 1126, None, "Norris, 2024 Miami GP (started P5, won: surprise)"),
    (858, 1126, None, "Sargeant, 2024 Miami GP (back-marker)"),
    (857, 1115, None, "Piastri, 2023 Qatar GP"),
    (817, 1065, None, "Ricciardo, 2021 Italian GP (started P2, won)"),
    (1, 1128, 10, "Hamilton, 2024 Monaco GP, grid P10 given in the message"),
]

# Words that show an explanation mentions a feature (approximate, for the fidelity metric).
MENTION = {
    "grid_eff": r"grid|\bP\d+\b|start", "rel_grid": r"grid|field|start",
    "is_pitlane": r"pit.?lane", "front_row": r"front.?row",
    "quali_pos": r"qualif", "quali_missing": r"qualif", "grid_minus_quali": r"qualif|penalt",
    "q1_gap_pct": r"\bQ1\b|qualif",
    "drv_podium_rate": r"podium rate|podiums? in the last|recent podium|last (5|five) races",
    "drv_avg_finish": r"average finish|finish(ed|ing)? (position|average)",
    "drv_dnf_rate": r"non.?finish|did not finish|DNF|retire|reliab",
    "drv_races_before": r"experience|races? (entered|before)|entries",
    "drv_career_podium_rate": r"career",
    "con_podium_rate": r"team.{0,30}podium", "con_avg_finish": r"team.{0,40}finish",
    "con_mech_dnf_rate": r"mechanical|reliab",
    "drv_pts_rel": r"points|leader|championship", "drv_rank_before": r"championship|standing",
    "con_pts_rel": r"team.{0,40}points|constructors", "field_size": r"cars|field",
    "round": r"round|season", "home": r"home",
}


def fidelity(text, contrib, k=3):
    top = contrib.abs().sort_values(ascending=False).index[:k]
    hit = [f for f in top if re.search(MENTION[f], text, re.I)]
    return len(hit) / k, list(top), hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=COMPARED)
    args = ap.parse_args()
    try:
        from retrieval import Retriever
        retriever = Retriever()
        retriever.run_template("race_entry_team", {"raceId": 1126, "driverId": 846})
    except Exception as e:
        print(f"Knowledge graph not reachable ({type(e).__name__}): cases run without graph facts.")
        retriever = None

    rows = []
    for did, rid, grid, note in CASES:
        st = P.prefill(did, rid, grid=grid)
        X = P.to_features(st.values, st.unknown)
        pred, sh = P.predict(X), P.explain_shap(X)
        facts, _ = P.graph_facts(retriever, did, rid, st.constructor_id) if retriever else ([], [])
        actual = P.actual_result(retriever, did, rid) if retriever else None
        info = P.race_info(rid)
        ctx = P.build_context(P.driver_name(did), info["race"], X, pred, sh, facts)
        print(f"\n=== {note}: p = {pred['probability']:.3f} -> "
              f"{'podium' if pred['podium'] else 'no podium'}  (additivity gap {sh['additivity_gap']:.1e})")
        for m in args.models:
            e = P.explain_text(ctx, m)
            first = e.rejected_text or (e.text if e.source == "llm" else "")
            fid, top, hit = fidelity(e.text, sh["contrib"])
            rows.append({
                "case": note, "driver": P.driver_name(did), "race": info["race"],
                "probability": round(pred["probability"], 4), "threshold": round(pred["threshold"], 4),
                "predicted": "podium" if pred["podium"] else "no podium",
                "actual": (actual or {}).get("Position_Text", "") if actual else "",
                "top3_shap": "; ".join(f"{f} {sh['contrib'][f] * 100:+.1f}pp" for f in top),
                "graph_facts": len(facts), "model": m, "source": e.source,
                "guard_ok": e.source == "llm", "causal_flag": bool(P.CAUSAL_RE.search(first or "")),
                "guard_problems": "; ".join(e.problems), "fidelity_top3": round(fid, 3),
                "features_mentioned": "; ".join(hit), "latency_ms": round(e.latency_ms),
                "prompt_tokens": e.prompt_tokens, "completion_tokens": e.completion_tokens,
                "error": e.error, "explanation": e.text,
            })
            print(f"  [{m}] {e.source}, fidelity {fid:.2f}, problems: {e.problems or '-'}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {OUT}")
    by = {}
    for r in rows:
        by.setdefault(r["model"], []).append(r)
    print("\nmodel                      guard_ok  causal_1st  fidelity  latency_ms")
    for m, rs in by.items():
        n = len(rs)
        print(f"{m:26s} {sum(r['guard_ok'] for r in rs) / n:8.2f} {sum(r['causal_flag'] for r in rs) / n:11.2f}"
              f" {sum(r['fidelity_top3'] for r in rs) / n:9.2f} {sum(r['latency_ms'] for r in rs) / n:11.0f}")


if __name__ == "__main__":
    main()
