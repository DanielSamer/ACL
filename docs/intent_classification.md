# Step 2: Intent Classification (Section 1.a)

## Summary

| Method | Accuracy | Coverage (answered) | Accuracy when answered | Asked to rephrase | Wrong answers | Latency |
|---|---|---|---|---|---|---|
| Rule-based | 76.9% | 100% | 76.9% | 0 | 25 | 0.5 ms |
| **Embedding (bge-small + masking + option C), deployed** | **92.6%** | **95.4%** | **97.1%** | **5** | **3** | ~20 ms |

The test set has **108 questions**: 10 intents × 8 questions (more for some), 20 `out_of_scope` questions
(10 of them unanswerable F1 questions, added for option C), 11 follow-up turns, and 4 historic-driver
questions (section 9). 13 questions were rewritten in section 10 because they were near-copies of the
classifier's examples, which the PDF forbids. Asking the user to rephrase counts as **wrong** in the
accuracy column.

Re-run: `.venv/Scripts/python eval/eval_intents.py`. Outputs are in `eval/results/`
(`confusion_*.png/csv`, `intent_predictions.csv`, `intent_summary.csv`, `threshold_tuning.csv`,
`refuse_tuning.csv`).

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
* **Minimum score (0.74)** and **margin (0.01)**: if the best score is below the minimum, or the best
  two intents are too close, the classifier asks the user to rephrase.
* If the nearest intent is `out_of_scope` and no rule gate fired, it **asks** rather than refusing.

**Threshold tuning** uses only the examples, never the test set: a leave-one-out grid search over
MARGIN ∈ [0, 0.10], with MIN_SCORE fixed to the in-scope envelope (see section 10). The utility is +1 for a correct answer,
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
* It is far more accurate than the rules: 92.6% vs 76.9% (final run). On paraphrases it scores 88% vs 42%,
  because similarity generalises to new wordings that no regex anticipated.
* When unsure, it asks instead of guessing: 4 rephrase requests and only 3 wrong answers in 94.
* It meets every PDF rule: a minimum score and margin, no out-of-scope decision by similarity alone
  (the rule gates in section 2), and follow-ups that keep the cached intent.
* It is fast (~29 ms per message on CPU), local and free, with no API key.
* Known cost: the PDF example "Which driver gained the most places from the grid at Monza in 2021?"
  has a margin of 0.001 between qualifying_grid and race_circuit_facts, so the assistant asks the
  user to rephrase. Adding more example phrasings for grid gains would make the margin clearer.
* The rule-based classifier is kept only for the comparison in the report (`eval/eval_intents.py`).

---

## 8. Refusing F1 questions the graph cannot answer (option C)

**Problem:** the PDF (2.a, 5) says *questions the graph cannot answer* must be refused. Our named-topic
rules only caught the topics they listed (standings, tyres, …). Unlisted ones were routed to a template:
"Tell me about the history of Ferrari" went to `constructor_performance` (similarity 0.81).
The embedding may not refuse on its own (1.a: *"not out of scope by similarity alone"*).

**Fix: refuse only when a RULE and the SIMILARITY both agree** (`intent_embed.unanswerable`):
1. **Rule:** the question contains none of the *answerable words*, i.e. words that ask for something the
   Milestone 2 graph stores (points, wins, podium, finish, grid, pole, Q3, pit stop, fastest lap,
   retirement, races held, where/country, champion, changed teams, compare…). The list is derived from
   the schema properties and our examples (`intent_common._ANSWERABLE_PATTERNS`).
2. **Similarity:** the best in-scope similarity is below `REFUSE_SCORE`, or the nearest examples are
   out-of-scope examples.

Both must hold, so a refusal always has rule evidence. Unusual wordings of real questions ("How
**dependable** were Haas cars?") are still answered, because they are close to an intent.

**Tuning (examples only, leave-one-out):** 10 unanswerable F1 example phrasings were added to the
out-of-scope examples (history, design, horsepower, regulations, fans, weight, tickets, …).
`REFUSE_SCORE` = **0.76** refuses 10/10 of them and wrongly refuses **0/108** in-scope examples
(`eval/results/refuse_tuning.csv`).

**Test:** 10 new unanswerable F1 questions, worded differently from the examples (ids 95–104).

| | Before (94 questions) | After (104 questions) |
|---|---|---|
| Unanswerable F1 questions refused (embedding) | not measured; probes such as "history of Ferrari" were **answered** | **10/10** |
| "Most talented F1 driver ever?" (#78) | rephrase | **refused** |
| Wrong refusals of in-scope test questions | 0 | **0** |
| Embedding accuracy | 92.6% | **94.2%** |

**Known limits**
* "How fast is an F1 car?" is refused only just (best similarity 0.75 vs threshold 0.76).
* The named-topic rule "top speed" still wrongly refuses "top speed of the fastest lap", which the graph
  *can* answer (`fastestLapSpeed`). This is a separate fix (problem 3c).

---

## 9. Names from the knowledge graph (fix for wrong refusals)

**Problem:** the "is this about F1?" rule and the entity masking used a short hand-written name list
(`f1_lexicon.py`), written in Step 2 before the graph was available. It recognised only **128 of the
861** drivers in the graph, so "How did **Brambilla** do in 1975?" was **refused** (no F1 word found),
although the graph has his 78 races. Masking also missed those names.

**Fix:** both now use the names Step 3 already builds from the graph (`data/gazetteer.json`: 861 drivers,
212 constructors, 77 circuits + aliases). `f1_lexicon.py` stays only as a fallback.
Names that are ordinary English words ("Speed", "Driver", "Hill", "March", "Era", "Point", "Fair") only
count with a capital letter, and not as the first word of a sentence, so "What speed is light?" or
"Is it fair to say…" are not taken as F1 (`gazetteer.COMMON_WORDS`, reviewed by hand from the real
name list). Accents are handled ("Gené").

| | Before | After |
|---|---|---|
| Real drivers recognised as F1 | 128 / 861 | **861 / 861** |
| "How did Brambilla do in 1975?" | refused | `driver_performance` |
| "What were Jo Siffert's results?" | refused | answered / rephrase (no wrong refusal) |
| Historic-driver test questions (#105–108) refused | 2 / 4 (#105, #106) | **0 / 4** |
| Embedding accuracy on the previous 104 questions | 94.2% | 94.2% (no regression) |

**Also fixed (Step 3 bug found here):** the Imola circuit "Autodromo Enzo e Dino **Ferrari**" produced the
short alias "ferrari", so "How many points did Ferrari score?" found the *circuit*. Short circuit aliases
can no longer take a team's or a driver's name.

---

## 10. Section 1 re-audit fixes (final run)

| # | Problem | Fix | Evidence |
|---|---|---|---|
| 1 | `MIN_SCORE` = 0.30 never fired | Set from the in-scope envelope: the lowest leave-one-out score of any in-scope example − 0.01 = **0.74** (`tune_thresholds`). The grid search alone could not set it, because no out-of-scope example reaches `decide()`: the rules and option C catch them first. | Now fires: "And his poles that year?" (0.72) → rephrase |
| 2 | 13 test questions were near-copies of examples (masked similarity ≥ 0.95), against PDF 1.a *"phrase them differently"* | Rewrote them with different sentence structure, same intent | Max similarity to any example is now < 0.95 (mean 0.85) |
| 3 | "top speed" refused "top speed of the fastest lap", which the graph stores (`fastestLapSpeed`) | Refuse "top speed" only when no lap is mentioned | Lap speed → `fastest_laps`; "top speed of an F1 car" → refused |
| 4 | The PDF example "gained the most places from the grid at Monza 2021" → rephrase (margin 0.001) | +2 grid-gain and +2 "who won at <circuit>" example phrasings | Now `qualifying_grid` (margin 0.14); "Who won at the Red Bull Ring in 2021?" → `race_circuit_facts` |
| 5 | Follow-up detection used the rule-based classifier's keywords, so the two approaches were not independent | The embedding classifier uses the shared, schema-based answerable words instead | Follow-up test items still 8/8 |
| 6 | Hand-written lists had no stated source | "Source:" comment above every list; refusals documented in `docs/refusals.md` | – |
| – | Questions about birth, nationality or age were routed to an intent; "laps led" → `fastest_laps` | Refusal rules: biography (no question type answers it), laps led (lap_times not in the KG) | "Where was Hamilton born?" → refused |

**Effect on the numbers.** Embedding 93.5% → **92.6%**, rule-based 84.3% → **76.9%**. Both drops come from
the rewritten test questions (#2) and the now-working minimum score (#1, one rephrase). The rule-based
classifier drops more, because the rewritten questions no longer reuse sentence patterns its rules
know. The new numbers are the honest ones.

**Remaining embedding errors (3 wrong, 5 rephrase):**
* wrong: "Who **finished first**…" → qualifying; "Who **qualified fastest**…" → fastest laps;
  "How many drivers **competed** in 2022?" → driver performance
* rephrase (margin): #30, #36, #42, #106; rephrase (minimum score): #93
