"""Evaluate both intent classifiers on the same labelled test set.

Run:  .venv/Scripts/python eval/eval_intents.py

Outputs (in eval/results/):
  intent_predictions.csv          - every question, gold, both predictions and reasons
  confusion_<method>.csv / .png   - confusion matrix per method
  intent_summary.csv              - accuracy, coverage, accuracy-when-answered, latency
  threshold_tuning.csv            - leave-one-out grid search for MIN_SCORE / MARGIN

How 'rephrase' is scored: asking the user to rephrase is NOT a correct answer, so
it counts as wrong in accuracy. We also report coverage (share of questions the
classifier answered) and accuracy on the answered ones.
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))

from intent_common import (REPHRASE, explicit_oos, has_answerable_cue,  # noqa: E402
                           has_f1_signal, normalize)
from intent_embed import EmbeddingClassifier            # noqa: E402
from intent_rules import RuleClassifier                 # noqa: E402
from intents import INTENT_LABELS                       # noqa: E402

OUT = os.path.join(HERE, "results")
LABELS = list(INTENT_LABELS)
PRED_LABELS = LABELS + ["rephrase"]


def tune_thresholds(clf: EmbeddingClassifier):
    """Leave-one-out on the classifier's OWN examples (the test set is never used).

    Each in-domain example is classified against all the other examples.
    Objective (utility): +1 correct, 0 ask to rephrase, -1 wrong.
    A wrong guess is worse than asking, but asking is not free either.
    (Run 1 used correct - 2*wrong, which made 'always ask' look optimal:
    MIN_SCORE went to 0.675 and the classifier asked on 52% of the test questions.)

    MIN_SCORE is set from the in-scope ENVELOPE: the lowest leave-one-out best score of any
    in-scope example, minus 0.01. Every supported question type scores at least this high
    against our examples, so a message below it is unlike all of them -> ask to rephrase.
    (The grid search alone cannot set it: no out-of-scope example reaches decide() - the
    refusal rules and option C catch them first - so 'reject nothing' always looked best and
    MIN_SCORE sat at the bottom of the grid, 0.30, where it never fired.)
    MARGIN is then chosen by the grid search with that MIN_SCORE.
    """
    rows = []
    idx = [i for i, l in enumerate(clf.labels) if l != "out_of_scope"]
    loo = [(clf.labels[i], clf.intent_scores(clf.example_vecs[i], exclude_index=i)) for i in idx]
    envelope = min(max(sc.values()) for _, sc in loo)
    min_fixed = float(np.floor((envelope - 0.01) * 100) / 100)
    for min_score in [min_fixed]:
        for margin in np.round(np.arange(0.0, 0.101, 0.01), 3):
            clf.min_score, clf.margin = float(min_score), float(margin)
            correct = wrong = asked = 0
            for gold, scores in loo:
                r = clf.decide(scores)
                if r.status == REPHRASE:
                    asked += 1
                elif r.label == gold:
                    correct += 1
                else:
                    wrong += 1
            n = len(loo)
            rows.append(dict(min_score=min_score, margin=margin, correct=correct, wrong=wrong,
                             asked=asked, objective=(correct - wrong) / n,
                             loo_accuracy=correct / n))
    df = pd.DataFrame(rows).sort_values(["objective", "loo_accuracy", "margin"],
                                        ascending=[False, False, True])
    best = df.iloc[0]
    clf.min_score, clf.margin = float(best.min_score), float(best.margin)
    return df, best


def tune_refuse(clf: EmbeddingClassifier):
    """Option C threshold, leave-one-out on the EXAMPLES only (test set never used).

    Positives = in-scope examples (must NOT be refused).
    Negatives = out-of-scope examples that reach this check (F1 words, no explicit rule):
                the unanswerable F1 questions, which SHOULD be refused.
    Objective = share of negatives refused - 2 * share of positives wrongly refused.
    """
    pos, neg = [], []
    for i, (lbl, text) in enumerate(zip(clf.labels, clf.example_texts)):
        norm = normalize(text)
        if lbl == "out_of_scope" and (explicit_oos(norm) or not has_f1_signal(norm, text)):
            continue                                   # already refused by the other rules
        scores = clf.intent_scores(clf.example_vecs[i], exclude_index=i)
        (neg if lbl == "out_of_scope" else pos).append((norm, scores))
    rows = []
    for tau in np.round(np.arange(0.50, 0.951, 0.01), 2):
        clf.refuse_score = float(tau)
        p_ref = sum(clf.unanswerable(n, sc) is not None for n, sc in pos)
        n_ref = sum(clf.unanswerable(n, sc) is not None for n, sc in neg)
        rows.append(dict(refuse_score=tau, positives=len(pos), wrongly_refused=p_ref,
                         negatives=len(neg), correctly_refused=n_ref,
                         objective=n_ref / len(neg) - 2 * p_ref / len(pos)))
    df = pd.DataFrame(rows).sort_values(["objective", "refuse_score"], ascending=[False, True])
    best = df.iloc[0]
    clf.refuse_score = float(best.refuse_score)
    return df, best


def run(clf, tests):
    preds, reasons, times = [], [], []
    for q, cached in zip(tests.question, tests.cached_intent):
        t0 = time.perf_counter()
        r = clf.classify(q, cached_intent=cached or None)
        times.append((time.perf_counter() - t0) * 1000)
        preds.append("rephrase" if r.status == REPHRASE else r.label)
        reasons.append(r.reason)
    return preds, reasons, times


def confusion(gold, pred):
    cm = pd.DataFrame(0, index=LABELS, columns=PRED_LABELS)
    for g, p in zip(gold, pred):
        cm.loc[g, p] += 1
    return cm


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center",
                        color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    tests = pd.read_csv(os.path.join(HERE, "intent_testset.csv"), keep_default_na=False)
    print(f"Test set: {len(tests)} questions, "
          f"{tests.gold_intent.value_counts().min()} minimum per intent\n")

    rule = RuleClassifier()
    emb = EmbeddingClassifier()
    tuning, best = tune_thresholds(emb)
    tuning.to_csv(os.path.join(OUT, "threshold_tuning.csv"), index=False)
    refuse_tuning, rbest = tune_refuse(emb)
    refuse_tuning.to_csv(os.path.join(OUT, "refuse_tuning.csv"), index=False)
    print(f"Option C REFUSE_SCORE chosen by leave-one-out on examples: {rbest.refuse_score} "
          f"(refuses {int(rbest.correctly_refused)}/{int(rbest.negatives)} unanswerable examples, "
          f"wrongly refuses {int(rbest.wrongly_refused)}/{int(rbest.positives)} in-scope examples)")
    print(f"Embedding thresholds chosen by leave-one-out on examples: "
          f"MIN_SCORE={best.min_score}, MARGIN={best.margin} "
          f"(LOO accuracy {best.loo_accuracy:.2%}, wrong={int(best.wrong)}, asked={int(best.asked)})\n")

    summary, out = [], tests.copy()
    for clf in (rule, emb):
        preds, reasons, times = run(clf, tests)
        out[f"pred_{clf.name}"] = preds
        out[f"reason_{clf.name}"] = reasons
        gold = tests.gold_intent.tolist()
        correct = np.array([g == p for g, p in zip(gold, preds)])
        answered = np.array([p != "rephrase" for p in preds])
        cm = confusion(gold, preds)
        cm.to_csv(os.path.join(OUT, f"confusion_{clf.name}.csv"))
        plot_cm(cm, f"Intent confusion matrix - {clf.name} "
                    f"(accuracy {correct.mean():.1%})",
                os.path.join(OUT, f"confusion_{clf.name}.png"))
        summary.append(dict(
            method=clf.name, n=len(gold), accuracy=round(correct.mean(), 4),
            coverage=round(answered.mean(), 4),
            accuracy_when_answered=round(correct[answered].mean(), 4) if answered.any() else 0,
            asked_to_rephrase=int((~answered).sum()),
            wrong_answers=int((answered & ~correct).sum()),
            mean_latency_ms=round(float(np.mean(times)), 2)))

        print(f"==== {clf.name} ====")
        print(f"accuracy {correct.mean():.2%} | coverage {answered.mean():.2%} | "
              f"asked to rephrase {(~answered).sum()} | wrong {(answered & ~correct).sum()}")
        per_cat = pd.Series(correct, index=tests.category).groupby(level=0).mean()
        print("accuracy by category:", per_cat.round(2).to_dict())
        print(cm.to_string(), "\n")

    pd.DataFrame(summary).to_csv(os.path.join(OUT, "intent_summary.csv"), index=False)
    out.to_csv(os.path.join(OUT, "intent_predictions.csv"), index=False)
    print(pd.DataFrame(summary).to_string(index=False))

    wrong = out[(out.pred_rule_based != out.gold_intent) | (out.pred_embedding != out.gold_intent)]
    print(f"\nQuestions at least one method got wrong ({len(wrong)}):")
    for _, r in wrong.iterrows():
        print(f"  [{r.id}] {r.question}\n      gold={r.gold_intent} | rule={r.pred_rule_based} "
              f"| emb={r.pred_embedding}")


if __name__ == "__main__":
    main()
