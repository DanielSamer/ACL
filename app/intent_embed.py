"""Approach 2 (neural) - embedding-similarity intent classification.

How it works
------------
* Model: 'BAAI/bge-small-en-v1.5' (33M parameters, runs on CPU, free and local, no
  API key). It was chosen over all-MiniLM-L6-v2 and all-mpnet-base-v2 by leave-one-out
  accuracy on the example phrasings (76.9% vs 67.6% / 75.0%, with masking).
* Entity masking: names, teams, circuits and years are replaced by 'driver', 'team',
  'circuit', 'year' before embedding, so similarity reflects the QUESTION TYPE and not
  the names it mentions (see intent_common.mask_entities).
* At start-up, every example phrasing in intent_examples.py is embedded ONCE.
* For a message: score(intent) = highest cosine similarity to any of that intent's
  examples. best = top intent, second = runner-up intent.
* Ask to rephrase instead of guessing when
      best score < MIN_SCORE            (not similar to anything we know), or
      best - second < MARGIN            (too close between two intents).
* Out of scope is NEVER decided by similarity alone (PDF rule). It needs a rule:
      explicit out-of-scope rule, or no F1 term at all  -> out_of_scope
      option C - RULE + SIMILARITY must BOTH agree:
        the question contains no 'answerable' word (asks for nothing the graph stores)
        AND it is not close to any supported question (best in-scope score < REFUSE_SCORE,
        or the nearest examples are the out_of_scope ones)  -> out_of_scope
      nearest intent is out_of_scope but no rule fired  -> ask to rephrase
* Follow-ups: a message with no answerable word that looks like a follow-up keeps the cached
  intent (shared rule in intent_common.py; it does NOT use approach 1's keyword lists).
"""
import numpy as np

from intent_common import (OK, OUT_OF_SCOPE, REPHRASE, IntentResult, explicit_oos,
                           has_answerable_cue, has_f1_signal, is_followup, mask_entities,
                           normalize, resolve_followup)
from intent_examples import EXAMPLES

MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Chosen on the EXAMPLES only (never on the test set), see eval/eval_intents.py -> tune_thresholds().
# MIN_SCORE = the lowest leave-one-out score of any in-scope example, minus 0.01: every
# supported question type scores at least this, so a message below it is unlike all of them.
MIN_SCORE = 0.74
MARGIN = 0.01
# Option C: below this best IN-SCOPE similarity, a question with no answerable word is
# refused. Tuned by leave-one-out on the examples (eval_intents.py -> tune_refuse()).
REFUSE_SCORE = 0.76


class EmbeddingClassifier:
    name = "embedding"

    def __init__(self, model=None, min_score=MIN_SCORE, margin=MARGIN, examples=EXAMPLES,
                 model_name=MODEL_NAME, use_mask=True, refuse_score=REFUSE_SCORE):
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
        self.model = model
        self.use_mask = use_mask
        self.refuse_score = refuse_score
        self.min_score = min_score
        self.margin = margin
        self.labels, texts = [], []
        for label, phrases in examples.items():
            for p in phrases:
                self.labels.append(label)
                texts.append(p)
        self.labels = np.array(self.labels)
        self.example_texts = texts
        self.example_vecs = self.embed(texts)          # embedded once
        self.intent_names = list(examples)

    def embed(self, texts):
        if self.use_mask:
            texts = [mask_entities(t) for t in texts]
        return self.model.encode(list(texts), normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def intent_scores(self, vec, exclude_index=None) -> dict:
        sims = self.example_vecs @ vec
        if exclude_index is not None:
            sims = sims.copy()
            sims[exclude_index] = -1.0
        return {lbl: float(sims[self.labels == lbl].max()) for lbl in self.intent_names}

    def decide(self, scores: dict) -> IntentResult:
        """Threshold + margin decision on similarity scores (rules already applied)."""
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (best, s1), (_, s2) = ranked[0], ranked[1]
        rounded = {k: round(v, 3) for k, v in ranked}
        if s1 < self.min_score:
            return IntentResult(None, REPHRASE,
                                f"embedding: best score {s1:.2f} < minimum {self.min_score}", rounded)
        if s1 - s2 < self.margin:
            return IntentResult(None, REPHRASE,
                                f"embedding: margin {s1 - s2:.3f} < {self.margin} "
                                f"({best} vs {ranked[1][0]})", rounded)
        if best == "out_of_scope":
            return IntentResult(None, REPHRASE,
                                "embedding: nearest is out_of_scope but no rule confirms it, "
                                "so we ask instead of refusing", rounded)
        return IntentResult(best, OK, f"embedding: cosine {s1:.2f}, margin {s1 - s2:.2f}", rounded)

    def classify(self, message: str, cached_intent: str | None = None) -> IntentResult:
        norm = normalize(message)

        reason = explicit_oos(norm)
        if reason:
            return IntentResult("out_of_scope", OUT_OF_SCOPE, f"rule gate: {reason}")

        # 'names an intent' = asks for something the graph stores (shared, schema-based rule),
        # independent of the rule-based classifier's keyword lists
        intent_named = has_answerable_cue(norm)
        if is_followup(norm, intent_named):
            return resolve_followup(cached_intent, "rule gate")

        if not has_f1_signal(norm, message):
            return IntentResult("out_of_scope", OUT_OF_SCOPE, "rule gate: no Formula 1 term found")

        vec = self.embed([message])[0]
        scores = self.intent_scores(vec)
        refused = self.unanswerable(norm, scores)
        if refused:
            return refused
        return self.decide(scores)

    def unanswerable(self, norm: str, scores: dict) -> IntentResult | None:
        """Option C: refuse only when the RULE and the SIMILARITY both say 'unanswerable'."""
        if has_answerable_cue(norm):
            return None
        in_scope = {k: v for k, v in scores.items() if k != "out_of_scope"}
        best_in = max(in_scope.values())
        nearest_oos = max(scores, key=scores.get) == "out_of_scope"
        if best_in < self.refuse_score or nearest_oos:
            why = ("nearest examples are out-of-scope ones" if nearest_oos
                   else f"best in-scope similarity {best_in:.2f} < {self.refuse_score}")
            return IntentResult("out_of_scope", OUT_OF_SCOPE,
                                f"rule + similarity: asks for nothing the graph stores, and {why}",
                                {k: round(v, 3) for k, v in scores.items()})
        return None


if __name__ == "__main__":
    clf = EmbeddingClassifier()
    for q in ["How many wins did Hamilton have at Silverstone before 2020?",
              "Who finished ahead more often, Norris or Ricciardo at McLaren?",
              "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
              "What about Norris?"]:
        r = clf.classify(q, cached_intent="driver_performance")
        print(f"{q:65s} -> {r.label} [{r.status}] {r.reason}")
