# Step 2: Intent Classification (Section 1.a)

## Summary

| Method | Accuracy | Coverage (answered) | Accuracy when answered | Asked to rephrase | Wrong answers | Latency |
|---|---|---|---|---|---|---|
| Rule-based | 83.0% | 100% | 83.0% | 0 | 16 | 0.2 ms |
| **Embedding (bge-small + masking), deployed** | **92.6%** | **95.7%** | **96.7%** | **4** | **3** | ~29 ms |

The test set has **94 questions**: 10 intents × 8 questions (9 for `driver_performance`, 10 for
`out_of_scope`), plus 11 follow-up turns. Asking the user to rephrase counts as **wrong** in the
accuracy column.

Re-run: `.venv/Scripts/python eval/eval_intents.py`. Outputs are in `eval/results/`
(`confusion_*.png/csv`, `intent_predictions.csv`, `intent_summary.csv`, `threshold_tuning.csv`).

---

## 1. Label set
These are the 10 intents from Step 1 (`app/intents.py`). `out_of_scope` and `podium_prediction`
are included. The classifiers can also output two statuses besides a label:
* `followup`: the message names no new intent, so the cached intent is kept.
* `rephrase`: the classifier is unsure and asks the user instead of guessing.

## 2. Shared rule gates (used by all methods)
File: `app/intent_common.py`

| Gate | What it does | Why |
|---|---|---|
| Explicit out-of-scope rule | Two lists: non-F1 words (football, recipe, NBA…) and F1 topics not in the graph (standings, sprints, tyres, weather, lap-by-lap, salaries, "greatest ever"…) | Out of scope is decided by a rule, never by similarity alone (PDF requirement) |
| Follow-up rule | No intent words, plus a cue ("and…", "what about…") or a very short message containing only a name or year | "And in 2020?", "What about Norris?" and "2021?" keep the cached intent |
| No-F1-signal rule | No F1 term, driver, team or circuit name at all, so the message is out of scope | "Explain how neural networks work" |

"How many points did **he** score in 2019?" names an intent ("points"), so it is classified normally.
The driver "he" comes from the entity cache (Step 3). An out-of-scope message returns
`out_of_scope` and never changes the cache.

## 3. Approach 1: Rule-based (`app/intent_rules.py`)
* Each intent has weighted regex patterns: keywords plus **paraphrase patterns**. Examples:
  `out-qualified`, `who … more … X or Y`, `how many GPs were held at`, `gained the most places`.
* "Stat words" (points, wins, podiums, average finish, …) count for both the driver and the
  constructor intent. A team name or "they" points to constructor; a driver name or "he" points to driver.
* Ties are broken by a fixed priority (most specific intent first).

**Strengths:** fast, transparent and fully explainable; 100% on follow-ups and out-of-scope questions.
**Weakness:** paraphrases it has no pattern for (46% accuracy on the paraphrase category).
For example, "How **dependable** were Haas cars", "Norris **against** Piastri… who came out **in front**"
and "Which race **opened** the 2021 season?" fall through to `out_of_scope`.

## 4. Approach 2: Embedding similarity (`app/intent_embed.py`)
* Model: **BAAI/bge-small-en-v1.5** (33M parameters, local, free, CPU).
* 12 example phrasings per intent (`app/intent_examples.py`) are embedded **once** at start-up.
* `score(intent)` is the highest cosine similarity to that intent's examples.
* **Minimum score (0.30)** and **margin (0.01)**: if the best score is below the minimum, or the best
  two intents are too close, the classifier asks the user to rephrase.
* If the nearest intent is `out_of_scope` and no rule gate fired, it **asks** rather than refusing.

**Threshold tuning** uses only the examples, never the test set: a leave-one-out grid search over
MIN_SCORE ∈ [0.30, 0.70] and MARGIN ∈ [0, 0.10]. The utility is +1 for a correct answer,
0 for asking, and −1 for a wrong answer.

---

## 5. Improvement log (before/after)

**Problem (run 1):** the first embedding classifier (all-MiniLM-L6-v2, no masking) scored only
**42.6%** and asked the user to rephrase on **52%** of questions.

**Diagnosis:**
1. Even without any thresholds, leave-one-out accuracy on the examples was only 43%. The model matched
   on *names and years* ("…did **Leclerc** get in **2019**") rather than on the *question type*.
2. The tuning objective (correct − 2·wrong) made asking free, so the grid search pushed MIN_SCORE to 0.675.

**Fixes, with an ablation in which each row is re-tuned** (`eval/ablation_embedding.py`):

| Model | Entity masking | Objective | LOO acc. | Test accuracy | Coverage | Wrong |
|---|---|---|---|---|---|---|
| MiniLM | no | correct − 2·wrong | 20.4% | 42.6% | 47.9% | 5 |
| MiniLM | no | correct − wrong | 24.1% | 46.8% | 55.3% | 8 |
| MiniLM | **yes** | correct − wrong | 61.1% | 85.1% | 92.6% | 7 |
| bge-small | no | correct − wrong | 25.9% | 48.9% | 64.9% | 15 |
| **bge-small** | **yes** | correct − wrong | **74.1%** | **92.6%** | **95.7%** | **3** |

**Entity masking was the main fix** (+38 points for MiniLM). Masking replaces names, teams, circuits and
years with `driver`, `team`, `circuit` and `year` before embedding. Changing the model added
another +7.5 points.

## 6. Remaining errors (embedding)
| # | Question | Gold | Predicted | Stage / cause |
|---|---|---|---|---|
| 30 | What position did Alonso finish at the 2023 Monaco GP? | race_circuit_facts | rephrase | top two intents too close (margin rule) |
| 36 | In 2022, how many sessions did Norris reach the final part of qualifying? | qualifying_grid | rephrase | top two intents too close (margin rule) |
| 42 | Which crew had the quickest stop at the 2022 Dutch Grand Prix? | pit_stops | rephrase | top two intents too close (margin rule) |
| 28 | Who finished first at the 2018 Abu Dhabi Grand Prix? | race_circuit_facts | qualifying_grid | "finished first" is close to "started first" in the examples |
| 40 | Who qualified fastest for the 2021 Belgian Grand Prix? | qualifying_grid | fastest_laps | the word "fastest" pulls it towards fastest laps |
| 52 | How many drivers competed in the 2022 season? | season_history | driver_performance | the masked sentence ("driver … year") resembles driver-stat examples |
| 78 | Who is the most talented F1 driver ever? | out_of_scope | rephrase | by design: no rule fired, and similarity alone may not refuse |

## 7. Decision: deploy embedding similarity
* The neural approach chosen is **embedding similarity** (not LLM classification), and it is the
  only classifier the app uses (`app/intent_classifier.py`).
* It is far more accurate than the rules: 92.6% vs 83.0%. On paraphrases it scores 88% vs 46%,
  because similarity generalises to new wordings that no regex anticipated.
* When unsure, it asks instead of guessing: 4 rephrase requests and only 3 wrong answers in 94.
* It meets every PDF rule: a minimum score and margin, no out-of-scope decision by similarity alone
  (the rule gates in section 2), and follow-ups that keep the cached intent.
* It is fast (~29 ms per message on CPU), local and free, with no API key.
* Known cost: the PDF example "Which driver gained the most places from the grid at Monza in 2021?"
  has a margin of 0.001 between qualifying_grid and race_circuit_facts, so the assistant asks the
  user to rephrase. Adding more example phrasings for grid gains would make the margin clearer.
* The rule-based classifier is kept only for the comparison in the report (`eval/eval_intents.py`).
