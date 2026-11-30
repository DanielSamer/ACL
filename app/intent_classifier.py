"""The deployed intent classifier (one import for the rest of the app).

Deployed: EMBEDDING SIMILARITY ONLY (bge-small-en-v1.5 + entity masking, minimum
score + margin). The required PDF rules are kept: out of scope is never decided by
similarity alone, and follow-ups keep the cached intent (rule gates in intent_common.py).

The rule-based classifier (intent_rules.py) is NOT used by the app. It exists only
for the comparison the PDF requires (eval/eval_intents.py).
Test set (108 questions): rule-based 76.9%, embedding 92.6%. See docs/intent_classification.md.
"""
from intent_embed import EmbeddingClassifier


def load_classifier() -> EmbeddingClassifier:
    return EmbeddingClassifier()
