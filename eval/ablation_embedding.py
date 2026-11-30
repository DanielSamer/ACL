"""Ablation for the embedding classifier: which change fixed run 1?

Run: .venv/Scripts/python eval/ablation_embedding.py
Each row re-tunes MIN_SCORE/MARGIN on the examples (leave-one-out), then scores the test set.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
import eval_intents as ev                                # noqa: E402
from intent_embed import EmbeddingClassifier            # noqa: E402

CONFIGS = [  # (model, mask, objective_wrong_weight)
    ("sentence-transformers/all-MiniLM-L6-v2", False, 2),   # run 1
    ("sentence-transformers/all-MiniLM-L6-v2", False, 1),
    ("sentence-transformers/all-MiniLM-L6-v2", True, 1),
    ("BAAI/bge-small-en-v1.5", False, 1),
    ("BAAI/bge-small-en-v1.5", True, 1),                    # deployed
]

tests = pd.read_csv(os.path.join(HERE, "intent_testset.csv"), keep_default_na=False)
rows = []
for model, mask, wrong_w in CONFIGS:
    clf = EmbeddingClassifier(model_name=model, use_mask=mask)
    tuning, _ = ev.tune_thresholds(clf)
    tuning["objective"] = (tuning.correct - wrong_w * tuning.wrong) / (
        tuning.correct + tuning.wrong + tuning.asked)
    best = tuning.sort_values(["objective", "loo_accuracy", "margin"],
                              ascending=[False, False, True]).iloc[0]
    clf.min_score, clf.margin = float(best.min_score), float(best.margin)
    preds, _, _ = ev.run(clf, tests)
    correct = np.array([g == p for g, p in zip(tests.gold_intent, preds)])
    answered = np.array([p != "rephrase" for p in preds])
    rows.append(dict(model=model.split("/")[-1], mask=mask, objective=f"correct-{wrong_w}*wrong",
                     min_score=best.min_score, margin=best.margin,
                     loo_accuracy=round(best.loo_accuracy, 3),
                     test_accuracy=round(correct.mean(), 3), coverage=round(answered.mean(), 3),
                     wrong=int((answered & ~correct).sum())))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "results", "embedding_ablation.csv"), index=False)
print(df.to_string(index=False))
