# Graph-RAG Formula 1 Assistant: Experiments, Results and Improvements

**ACL, Milestone 3**

**Team:** 83  
**Members:** Youssef Tamer · Mohamed Tamer · Mohamed Ali · Daniel Samer

---

The deployed assistant routes questions with an embedding classifier (92.6% intent accuracy, against 76.9%
for rules). On the same retrieved rows, gpt-oss-120b and Qwen 3.8 27B reach 1.000 correctness and 1.000
faithfulness with few-shot prompts, while ALLaM 2 7B reaches 0.767 and 0.733. The before-and-after
experiment on that weakest metric was run: a prompt rule meant to fix it lowered it to 0.633, so it was
recorded and reverted. One item is still open: the two raters' scores for the qualitative sheet (section 5).

## 1. System architecture

Questions (top row) and predictions (bottom row) are separate paths that share one Neo4j knowledge graph.

```mermaid
flowchart LR
    subgraph Q[Question path]
        Q1["Q1 Preprocessing<br/>intent: bge-small embeddings + rule gates<br/>entities + session cache<br/>follow-ups, clarifying questions"]
        Q2["Q2 Retrieval<br/>25 Cypher templates<br/>entities as parameters<br/>named columns, LIMIT / aggregation<br/>empty → no-data reply"]
        Q3["Q3 Language model<br/>rows-only prompt<br/>zero- or few-shot<br/>2 models side by side<br/>error → direct reading"]
        Q4["Q4 Chat view<br/>Streamlit, one thread<br/>trace: intent, Cypher, rows, subgraph<br/>entity cache shown"]
        Q1 --> Q2 --> Q3 --> Q4
    end
    KG[("Neo4j knowledge graph<br/>Milestone 2 schema, unchanged<br/>Driver, Constructor, Circuit, Race, Season,<br/>Result, Qualifying, PitStop, Status")]
    Q2 -- "Cypher + parameters" --> KG
    KG -- rows --> Q2
    subgraph P[Prediction path]
        P1["P1 Input form<br/>pre-filled from the chat or manual<br/>ranges checked, missing refused"]
        P2["P2 Saved Milestone 1 model<br/>logistic regression, loaded not retrained<br/>threshold 0.3518, live SHAP"]
        P3["P3 Explanation<br/>p, top contributions up and down,<br/>global SHAP, pre-race graph facts<br/>guard → retry → template"]
        P4["P4 Prediction view<br/>probability, class, actual finish<br/>SHAP plot beside the explanation"]
        P1 --> P2 --> P3 --> P4
    end
    Q1 -- "podium_prediction intent<br/>(fields pre-filled)" --> P1
    KG -- "pre-race facts<br/>(races strictly before)" --> P3
    Q1 -. "out of scope / unclear:<br/>refusal or rephrase, no retrieval" .-> Q4
```

A question passes through preprocessing, retrieval, the language model and the chat view. The language
model only turns the retrieved rows into sentences. It never writes Cypher, and it is not called for
refusals, clarifying questions or no-data replies. A message classified as `podium_prediction` leaves the
question path for the prediction view, with its fields pre-filled. There the saved Milestone 1 model scores
one row and SHAP is computed live. The explanation prompt receives the SHAP output together with pre-race
facts read from the same graph, restricted to races dated before the scored race. Every turn is logged with
the intent, entities, template, Cypher, rows, prompt, answer, model, latency and token counts.

## 2. Question types and examples

The assistant has ten intents: the seven required rows, fastest laps as our own extra, podium prediction and
out-of-scope. Each intent has four different sub-questions (not paraphrases), and 25 parameterised Cypher
templates answer them. The table gives one example per intent, with the rows its template returned from the graph.

| Intent | Entities needed (optional) | Example phrasing | Template | Result |
|---|---|---|---|---|
| driver_performance | driver (season, year range, circuit) | How many podiums did Leclerc get in 2022? | `driver_stats` | Charles Leclerc: 22 starts, 3 wins, 11 podiums, 291 points, average finish 5.5 |
| constructor_performance | constructor (season, year range, circuit) | How reliable was Williams between 2014 and 2021? | `constructor_stats` | 160 races, 320 entries, 0 wins, 16 podiums, 829 points, 266 classified, reliability 0.831 |
| head_to_head | two drivers (team, season or range) | Who finished ahead more often, Norris or Ricciardo at McLaren? | `h2h_finishes` | 44 shared races as teammates: Norris ahead 32, Ricciardo ahead 12 (276 vs 148 points) |
| race_circuit_facts | race, or circuit (driver) | Who won the 2019 German Grand Prix? | `race_podium` | 1st Max Verstappen (Red Bull, 26 points), 2nd Sebastian Vettel (Ferrari), 3rd Daniil Kvyat |
| qualifying_grid | driver or race (season, circuit) | Which driver gained the most places from the grid at Monza in 2021? | `grid_gains` | Valtteri Bottas, grid 19 to finish 3, +16 places |
| pit_stops | race, or driver and season | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `race_fastest_stops` | Oscar Piastri, stop 3 on lap 43, 27.489 s |
| season_history | season, or two seasons | Who scored the most points in 2016? | `season_leaders` | Nico Rosberg, 385 points and 9 wins (Hamilton: 380 points, 10 wins) |
| fastest_laps | race, driver or circuit (season) | Who set the fastest lap at the 2021 Italian Grand Prix? | `race_fastest_lap` | Daniel Ricciardo, 1:24.812 on lap 53 (245.894 km/h) |
| podium_prediction | driver, race (grid, qualifying position) | Predict Norris at the 2024 Miami Grand Prix. | prediction path, with 4 pre-race graph-fact templates | Podium probability 0.272 against a 0.3518 threshold, so "no podium" (he actually won) |
| out_of_scope | none | What were the standings after round 5 in 2022? | none (rule refusal) | "I don't have the knowledge to answer that question." |

31 of the 32 catalogue sub-questions return data directly. The other one ("How many wins did Hamilton have
at Silverstone before 2020?") first asks which Hamilton is meant, by the strict ambiguity rule.

All eight question intents cross at least two hops. The longest paths are the head-to-head templates, with
four hops: Driver ← Result → Race ← Result → Driver (the second driver's result in the same race). Six intents
are new compared with the five Milestone 2 queries. Where a template answers a Milestone 2 verification
query, the two return identical numbers.

### Test sets

| Test set | Size | What it contains |
|---|---|---|
| Intent classification (`eval/intent_testset.csv`) | 108 questions | all 10 intents; 20 out-of-scope (10 of them F1 questions the graph cannot answer); 11 follow-up turns; 4 historic-driver questions; 26 reworded (paraphrase) questions. None is a near-copy of a classifier example (masked similarity below 0.95). |
| Question answering (`eval/qa_testset.csv`) | 40 items in 33 conversations | 24 standard questions; 4 follow-ups (2 plain, 1 after an out-of-scope question, 1 with "he"); 2 ambiguous names, each with its clarifying reply ("Schumacher" → "Michael", "Rosberg" → "Nico"); 5 out-of-scope; 3 empty results (pit stops at the 1995 Monaco GP, fastest lap at the 1999 Japanese GP, Norris in 2010). The gold facts are the rows of the correct template at evaluation time, not hand-written numbers. |
| Prediction explanations (`eval/eval_predictions.py`) | 7 driver-and-race cases | 2 predicted podium (Verstappen Bahrain 2024, Leclerc Monaco 2024) and 5 predicted no podium, including two surprise winners (Norris Miami 2024, Ricciardo Monza 2021) and one grid value given in the message (Hamilton, P10) |

## 3. Intent comparison

The embedding classifier answers 92.6% of the 108 test questions correctly, against 76.9% for the rule-based
one, and it is the only classifier the app uses. Both were scored on the same labelled set (section 2).
Asking the user to rephrase counts as wrong in the accuracy column.

| Method | Accuracy | Answered | Accuracy when answered | Asked to rephrase | Wrong answers | Mean latency |
|---|---|---|---|---|---|---|
| Rule-based (weighted regex and paraphrase patterns) | 76.9% (83/108) | 100% | 76.9% | 0 | 25 | 0.34 ms |
| **Embedding similarity (bge-small-en-v1.5, entity masking, minimum score 0.74, margin 0.01), deployed** | **92.6% (100/108)** | 95.4% | 97.1% | 5 | 3 | 21.3 ms |

On plain questions the embedding classifier scores 43/46, against 37/46 for rules. On reworded questions it
scores 23/26 (88%) against 11/26 (42%), because similarity generalises to wordings no regex anticipated. Both
get all 20 out-of-scope questions and all 8 plain follow-ups right, since those are decided by shared rule
gates and never by similarity alone.

Confusion matrices (rows are the gold intent, columns the prediction). DP driver, CP constructor, H2H
head-to-head, RCF race and circuit facts, QG qualifying and grid, PS pit stops, SH season history, FL fastest
laps, PP podium prediction, OOS out of scope, RPH asked to rephrase.

**Rule-based**

| Gold \ Pred | DP | CP | H2H | RCF | QG | PS | SH | FL | PP | OOS | RPH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **DP** | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| **CP** | 0 | 6 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 3 | 0 |
| **H2H** | 0 | 0 | 6 | 0 | 1 | 0 | 0 | 0 | 0 | 3 | 0 |
| **RCF** | 1 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| **QG** | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| **PS** | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 1 | 0 |
| **SH** | 1 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 2 | 0 |
| **FL** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 2 | 0 |
| **PP** | 2 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 4 | 1 | 0 |
| **OOS** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |

**Embedding similarity (deployed)**

| Gold \ Pred | DP | CP | H2H | RCF | QG | PS | SH | FL | PP | OOS | RPH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **DP** | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| **CP** | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **H2H** | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **RCF** | 0 | 0 | 0 | 6 | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| **QG** | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 1 | 0 | 0 | 2 |
| **PS** | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 1 |
| **SH** | 1 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| **FL** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 |
| **PP** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| **OOS** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |

The rule-based errors are mostly questions its patterns do not cover: 18 of its 25 mistakes fall through to
out-of-scope ("How dependable were Haas cars between 2018 and 2022?"). The embedding errors are mainly
neighbouring intents ("Who qualified fastest for the 2021 Belgian Grand Prix?" went to fastest laps).

**Decision: deploy embedding similarity.** It is 15.7 points more accurate. It asks instead of guessing
(5 rephrase requests against 3 wrong answers). It runs locally on a CPU in about 21 ms, with no API key. It
meets the brief: a minimum score and a margin, no out-of-scope decision by similarity alone, and follow-ups
keep the cached intent. The rule-based classifier stays in the repository only for this comparison.

## 4. LLM comparison

Two larger models answer every item exactly, and the 7B model is the only one that invents facts. Three
models from three families and sizes were run on Groq's free tier at temperature 0: ALLaM 2 (7B), Qwen 3.8
(27B) and gpt-oss (120B, mixture of experts). Each received the same prompt (persona, context, task) and the
same retrieved rows for the 30 answerable items of the 40-item question-answering set. The gold rows are the
output of the correct template at evaluation time. A no-model baseline that reads the rows directly scores
1.000 on both metrics, which checks that the metrics find the gold values and never flag an exact reading.

| Model | Prompt | Correctness | Faithfulness | Out-of-scope refusal | Mean latency | Mean input tokens | Mean output tokens |
|---|---|---|---|---|---|---|---|
| Direct reading (no model) | none | 1.000 | 1.000 | 1.0 | 0 ms | 0 | 0 |
| ALLaM 2 (7B) | zero-shot | 0.800 | 0.800 | 1.0 | 496 ms | 599 | 92 |
| ALLaM 2 (7B) | few-shot | 0.767 | 0.733 | 1.0 | 504 ms | 2115 | 82 |
| Qwen 3.8 (27B) | zero-shot | 1.000 | 0.967 | 1.0 | 544 ms | 548 | 50 |
| Qwen 3.8 (27B) | few-shot | 1.000 | 1.000 | 1.0 | 689 ms | 1943 | 39 |
| gpt-oss (120B) | zero-shot | 1.000 | 1.000 | 1.0 | 799 ms | 541 | 91 |
| gpt-oss (120B) | few-shot | 1.000 | 1.000 | 1.0 | 624 ms | 1764 | 66 |

All 180 model calls succeeded. The metrics are:

* **Correctness:** every key value of the gold rows (numbers and names) appears in the answer. 0.656 may be
  written as 65.6%, and a name may be given in full or by surname.
* **Faithfulness:** the answer contains no number and no known driver or team name that is absent from the context.
* **Out-of-scope refusal:** share of the 5 out-of-scope items refused (5/5). It is the same for every model by
  design. Refusals are decided by rules **before** any model is called, so a model can never answer a question
  the graph cannot support, and it never has to be trusted to refuse. The LLM's own "the data does not say"
  behaviour is still exercised by rule 4 of the task (say when the results do not contain the answer).
  Example: after a follow-up about the wrong driver, both large models answered that they had no figures for
  Ralf Schumacher instead of using Michael's.
* **Latency and tokens:** per answer, means over the 30 items.

**Explanation fidelity** is measured on the prediction explainer, with 7 driver-and-race cases (2 predicted
podium, 5 predicted no podium) and one explanation per model. Fidelity is the share of the three largest local
SHAP contributions that the explanation names. A guard rejects causal wording and any number outside the
context, with one retry, and then falls back to a template built from the same SHAP values. SHAP uses the
Milestone 1 explainer setup (section 8).

| Model | Explanations kept from the model | Causal wording in first draft | Fidelity, top 3 features | Fidelity on model-written text only | Mean latency | Mean input tokens | Mean output tokens |
|---|---|---|---|---|---|---|---|
| ALLaM 2 (7B) | 6 of 7 | 0 of 7 | 0.762 | 0.722 (6 texts) | 1723 ms | 2536 | 374 |
| Qwen 3.8 (27B) | 6 of 7 | 1 of 7 | 0.905 | 0.889 (6 texts) | 1453 ms | 1900 | 194 |
| gpt-oss (120B) | 7 of 7 | 1 of 7 | 1.000 | 1.000 (7 texts) | 1774 ms | 1758 | 352 |

The full-set fidelity includes the template fallback, which names the top features by construction, so the
model-written column is the fairer comparison. Fidelity is checked with word patterns per feature, so it is
approximate. One ALLaM text (Hamilton, Monaco 2024) names none of the three largest contributions.

Findings:

* **Size matters most.** ALLaM 7B fails on 10 of 30 items zero-shot and 12 of 30 few-shot (wrong or missing
  values, or content not in the rows). Qwen 27B and gpt-oss 120B are exact, apart from one Qwen zero-shot answer.
* **Latency is similar.** Every model answers in about 0.5 to 0.8 s per grounded answer. Explanations are
  longer and take 1.5 to 1.8 s.
* **Deployed default in the chat:** gpt-oss-120b and Qwen 3.8 27B, both few-shot. Any two of the compared
  models can be selected side by side.

## 5. Qualitative sheet

The sheet covers 40 items (4 per intent), answered by each compared model, for two raters: fluency (1 to 5)
and causal language (yes or no). The scores are filled in by hand.

`python eval/qualitative_sheet.py` prints the 40 items and writes `eval/results/qualitative_sheet.csv` with
blank rater columns: 112 rows, which are 36 items × 3 models plus the 4 refusal items scored once.
`--generate` creates any missing answers (Groq key and Neo4j needed), and `--score` summarises the filled CSV
into `qualitative_summary.csv`.

* Items 1 to 32: the four sub-questions of each question-type intent. For the 15 questions that are also in
  the comparison set, its few-shot answers are reused. The other 17 (items 1, 3, 4, 5, 7, 8, 10, 11, 12, 14, 16,
  18, 24, 26, 28, 31, 32) were answered with the **same deployed prompt** on the rows of the correct template.
  Every item now has an answer from all three models (0 missing, 0 API errors).
* Items 33 to 36: four prediction cases (two podium, two no podium), from `eval_predictions.py`.
* Items 37 to 40: rule refusals, identical for every model.

**Fluency rubric (each rater scores alone)**

| Score | Meaning |
|---|---|
| 5 | Reads like a careful human analyst: natural, correct grammar, no filler, right length |
| 4 | Fluent, with one small awkward phrase or a little filler |
| 3 | Understandable, but stiff, repetitive or list-like where a sentence was needed |
| 2 | Hard to read: broken grammar, rambling, or unclear meaning |
| 1 | Not readable |

**Causal-language flag.** Mark Y when the text presents a feature, a statistic or a fact as the cause of a
result ("because of his grid slot he finished on the podium", "the reason he won"). Mark N when it only
describes values or says what the model relies on. The sheet also carries an automatic hint column from the
word list the prediction guard uses; the raters decide. The hint over-flags text such as "not causes of the
result" and misses softer wording such as "explains why", which is why this flag is scored by hand.

**The 40 items, with every model's answer** (few-shot, deployed prompt; for predictions, the text the app shows)

| # | Intent | Question | ALLaM 2 (7B) | Qwen 3.8 (27B) | gpt-oss (120B) |
|---|---|---|---|---|---|
| 1 | DP | How many points and wins did Verstappen have in 2023? | In 2023, Max Verstappen had 22 entries, started all 22 races, and achieved 19 wins, 21 podiums, and 530 points. His average finish was 1.27, reflecting his consistent performance throughout the season. However, the results from 2023 do not include the 2015-2023 season range requested. | In 2023, Max Verstappen scored 530.0 points and won 19 races. These figures cover Grand Prix results only. | In 2023 Max Verstappen scored 530.0 points and notched 19 wins. These figures cover Grand Prix results only. |
| 2 | DP | How many podiums did Leclerc get in 2022? | In 2022, Charles Leclerc had a great season. He made it to the podium 11 times, scoring 291 points with an average finish of 5.5. However, for the year 2018-2022, he had 3 wins, 11 podiums, 291 points, and an average finish of 5.5. | Charles Leclerc finished on the podium 11 times in 2022, based on Grand Prix results only. | Charles Leclerc recorded 11 podiums in the 2022 season. (Grand Prix results only.) |
| 3 | DP | How many wins did Hamilton have at Silverstone before 2020? (answered after choosing Lewis Hamilton) | In the 2007-2019 season, Lewis Hamilton achieved 6 wins at Silverstone Circuit before 2020. He started 13 races there, with an average finish of 3.46. The winning years at Silverstone for Hamilton are: 2008, 2014, 2015, 2016, 2017, and 2019. | Lewis Hamilton won 6 times at Silverstone before 2020, across 13 starts. | Lewis Hamilton recorded 6 wins at Silverstone up to and including the 2019 season (the data covers 2007‑2019). This figure reflects Grand Prix starts only, excluding any DNQ/DNPQ or withdrawn entries. |
| 4 | DP | What are Alonso's career wins, podiums and starts? | In the 2001-2024 period, Fernando Alonso competed in 404 races and started 402 of them. He achieved 32 victories, 106 podiums, and 2329 points. His average finish was 8.46, reflecting his overall performance in those races. | Fernando Alonso has 32 wins and 106 podiums from 402 starts in his career. These figures cover Grand Prix results only. | Fernando Alonso has 32 career wins, 106 podiums and 402 starts in Grand Prix races (sprint results are not included). |
| 5 | CP | How many points did McLaren score in 2021? | In the 2021 season, McLaren achieved a total of 5 podiums, 1 win, and 274 points. Their reliability was 0.955, which indicates a high number of classified finishes. The team had 42 classified finishes out of 44 attempts, which is a 95.45% reliability rate. | McLaren scored 274.0 points in 2021, based on Grand Prix results only. | McLaren scored 274.0 points in the 2021 season. (Grand Prix points only.) |
| 6 | CP | How reliable was Williams between 2014 and 2021? | In the period from 2014 to 2021, Williams achieved a reliability of 0.831. This means that 83.1% of their races were completed. The team had 320 entries, 266 classified finishes, and scored 829 points. / The scope of these figures is Grand Prix results only. | Between 2014 and 2021, Williams finished 266 of its 320 entries, giving a reliability of 83.1%. Over that span the team scored 829.0 points and 16 podiums, with no wins. | Between 2014 and 2021 Williams entered 320 Grand Prix starts, classified 266 of them, giving a reliability of 0.831 (about 83.1%). This figure reflects Grand Prix results only. |
| 7 | CP | How many races did Red Bull win in 2023? | In 2023, the Red Bull team achieved a remarkable season. They had 44 entries, won 21 races, and secured 30 podiums. Their total points were 790, with a reliability of 0.955. However, the question asks about the 2023 season, but the results provided are for the entire history of the Red Bull team. | Red Bull won 21 of the 22 races in 2023, scoring 790.0 points in total. | Red Bull won 21 races in the 2023 season. This figure reflects Grand Prix results only. |
| 8 | CP | What is Ferrari's best finish at Monza since 2015? | In regards to Ferrari's performance at the Monza circuit, their best finish was 1st place, achieved in 2015. Over the years 2015 to 2024, Ferrari participated in 20 races, won 2 Grand Prix, and had 8 podiums. / The scope of these results is Grand Prix results only, as requested. | Ferrari's best finish at Monza since 2015 is 1st place, achieved in 2 of their 10 races there. | Ferrari’s best finish at Monza since 2015 is 1st place. (Best Finish = best classified position.) |
| 9 | H2H | Who finished ahead more often, Norris or Ricciardo at McLaren? | In the head-to-head comparison of Lando Norris and Daniel Ricciardo during their shared races at McLaren, Lando Norris finished ahead of Daniel Ricciardo in 32 out of 44 races, while Ricciardo was ahead in 12 races. Lando Norris scored 276 points, and Daniel Ricciardo scored 148 points. These figures are from their shared races at McLaren in 2021 and 2022. | Lando Norris finished ahead of Daniel Ricciardo in 32 of their 44 shared races as McLaren teammates, compared to 12 for Ricciardo. | Lando Norris finished ahead of Daniel Ricciardo in 32 of the 44 races they both entered for McLaren, while Ricciardo was ahead in 12 races. This comparison covers only the shared McLaren races (2021‑2022). |
| 10 | H2H | Did Verstappen or Hamilton finish ahead more often in 2021? | In the 2021 season, Max Verstappen and Lewis Hamilton raced against each other in 22 races. They were teammates in 0 races. Max Verstappen finished ahead of Lewis Hamilton 11 times, while Lewis Hamilton finished ahead of Max Verstappen 11 times. Max Verstappen scored 388.5 points, while Lewis Hamilton scored 385.5 points. These figures are from their shared races only. | In the 22 races both entered in 2021, Verstappen and Hamilton finished ahead of each other an equal number of times—11 each. | In the 2021 season, Max Verstappen finished ahead of Lewis Hamilton in 11 races, and Hamilton finished ahead of Verstappen in 11 races as well. This comparison covers only the races that both drivers entered. |
| 11 | H2H | Who out-qualified whom more, Leclerc or Sainz in 2022? | In 2022, Charles Leclerc was ahead of Carlos Sainz in the qualifying battles, with Leclerc being 15 positions ahead of Sainz who was 7 positions ahead of Leclerc. They shared 22 sessions during the season. These results are from the Grand Prix races only. | In the 22 qualifying sessions they shared in 2022, Charles Leclerc out-qualified Carlos Sainz 15 times to 7. | In the 2022 season Charles Leclerc was ahead of Carlos Sainz in qualifying 15 times, while Sainz was ahead of Leclerc only 7 times, so Leclerc out‑qualified Sainz. (Qualifying data only.) |
| 12 | H2H | Who scored more points in 2020, Gasly or Albon? | In the 2020 season, Sebastian Vettel and Kimi Räikkönen competed together in 17 races. Out of those, Sebastian Vettel was ahead in 6 races, while Kimi Räikkönen was ahead in 11 races. Sebastian Vettel scored 75 points, while Kimi Räikkönen scored 105 points. | Alexander Albon scored more points than Pierre Gasly in 2020, with 105.0 to Gasly's 75.0 across the 17 races they both entered. | In the races they both entered in 2020, Alexander Albon scored 105.0 points while Pierre Gasly scored 75.0 points, so Albon earned more. This comparison covers only the shared Grand Prix events. |
| 13 | RCF | Who won the 2019 German Grand Prix? | In the 2019 German Grand Prix at Hockenheimring, Sebastian Vettel finished 2nd for Ferrari, Daniil Kvyat finished 3rd for Toro Rosso, and Max Verstappen didn't participate in this race. The scope of these results is Grand Prix only. | Max Verstappen won the 2019 German Grand Prix at Hockenheimring for Red Bull, with Sebastian Vettel (Ferrari) and Daniil Kvyat (Toro Rosso) completing the podium. | Max Verstappen won the 2019 German Grand Prix for Red Bull, earning 26 points. This is based on Formula 1 World Championship data (1950‑2024). |
| 14 | RCF | Where did Russell finish at the 2022 Brazilian Grand Prix? | In the 2022 Brazilian Grand Prix, George Russell started from P1 for Mercedes and finished P1, securing 26 points. He completed 71 laps and finished the race, with a status of "Finished". These results are from the 2022 Brazilian Grand Prix, focusing on the scope of the race results only. | George Russell finished 1st at the 2022 São Paulo Grand Prix, starting from grid position 1 and scoring 26.0 points. | George Russell started from pole and finished 1st at the 2022 São Paulo (Brazilian) Grand Prix, earning 26 points. This is based on Grand Prix results only. |
| 15 | RCF | How many Grands Prix have been held at Spa? | In regards to the Spa circuit, there have been a total of 57 Formula 1 races held there. The first race took place in 1950, and the last race happened in 2024. The Belgian Grand Prix is one of the races held at Spa. | Spa has hosted 57 World Championship Grands Prix, all under the name Belgian Grand Prix, from 1950 through 2024. | Spa has hosted 57 World Championship Grands Prix between 1950 and 2024. (World Championship rounds 1950‑2024) |
| 16 | RCF | Where is the Interlagos circuit located? | The Interlagos circuit, located in São Paulo, Brazil, has hosted Formula 1 races since 1973. The most recent race took place in 2024. The circuit has seen a total of 41 Brazilian Grands Prix and São Paulo Grands Prix. The scope of these figures is Grand Prix results only. | The Autódromo José Carlos Pace is located in São Paulo, Brazil. | The Autódromo José Carlos Pace circuit is located in São Paulo, Brazil. This information comes from the World Championship rounds data (1950‑2024). |
| 17 | QG | How many poles did Verstappen take in 2023? | In 2023, Max Verstappen achieved 13 pole positions, which means he started from the front row of the grid 16 times. He also made 19 Q3 appearances, indicating he was in the top 10 in qualifying 90% of the time. The average qualifying position for Max Verstappen was 3.0. The scope of these figures is Grand Prix results only. | Max Verstappen took 13 poles in 2023, out of 22 qualifying sessions. | Max Verstappen took 13 poles in the 2023 season. (Qualifying data only.) |
| 18 | QG | How many times did Albon reach Q3 in 2023? | In 2023, Alexander Albon had 6 appearances in Q3, which is Qualifying Phase 3. However, the results for Q3 and pole positions are not available for 2023. The scope of these figures is Grand Prix results only. | Alexander Albon reached Q3 6 times in 2023, across 22 qualifying sessions. | Alexander Albon reached Q3 six times in the 2023 season (out of 22 qualifying sessions). This figure comes from qualifying data (Q3 has been recorded since 2006). |
| 19 | QG | Which driver gained the most places from the grid at Monza in 2021? | In the 2021 Italian Grand Prix, Robert Kubica started 17th (Grid 17) and finished 14th, gaining 3 positions. Mick Schumacher started 18th (Grid 18) and finished 15th, also gaining 3 positions. / These results are from the Italian Grand Prix in 2021, focusing on Grand Prix results only. | Valtteri Bottas gained the most places at the 2021 Italian Grand Prix, moving up 16 spots from grid position 19 to finish 3rd. | Valtteri Bottas made the biggest jump at Monza in 2021, climbing from 19th on the grid to 3rd place – a gain of 16 places. (Classified finishers only.) |
| 20 | QG | Who was on pole for the 2022 Monaco Grand Prix? | In the 2022 Monaco Grand Prix, Kimi Räikon was 10th in the race, with a Q1 time of 1:12.848, Q2 time of 1:12.528, and Q3 time of 1:13.047. / Scope: Grand Prix results only | Charles Leclerc took pole for the 2022 Monaco Grand Prix, setting a Q3 time of 1:11.376 for Ferrari. | Charles Leclerc took pole for the 2022 Monaco Grand Prix, posting a best lap of 1:11.376. (Qualifying data exists only from 1994.) |
| 21 | PS | What was the fastest pit stop at the 2023 Qatar Grand Prix? | In the 2023 Qatar Grand Prix, Lando Norris had the fastest pit stop, completing 27 laps in 27.611 seconds. The next fastest pit stop belonged to Lando Norris, who made 3 pit stops, completing 44 laps in 27.677 seconds. The data for 2023 Qatar Grand Prix does not include information about pit stops for Sebastian Vettel in 2013. / Scope: Grand Prix results only. | The fastest pit stop at the 2023 Qatar Grand Prix was Oscar Piastri's third stop on lap 43, with a total pit-lane time of 27.489 seconds. | The quickest pit‑stop at the 2023 Qatar Grand Prix was Oscar Piastri’s third stop on lap 43, lasting 27.489 seconds. (Pit‑stop data only.) |
| 22 | PS | How many times did Hamilton pit at the 2021 Abu Dhabi Grand Prix? | In the 2021 Abu Dhabi Grand Prix, Lewis Hamilton made one pit stop on lap 14. His fastest pit stop took 21.595 seconds. However, the results do not provide information about the number of pit stops for Lewis Hamilton at this race. | Lewis Hamilton made 1 pit stop at the 2021 Abu Dhabi Grand Prix, on lap 14. | Lewis Hamilton made 1 pit stop at the 2021 Abu Dhabi Grand Prix (on lap 14). This figure comes from pit‑stop data (available from 2011) for that race. |
| 23 | PS | On average, how many stops per race did Norris make in 2023? | In 2023, Lando Norris had 21 races where he made pit stops, accumulating 52 stops throughout the season. His average number of stops per race that year was 2.48, and his fastest pit stop time was 18.076 seconds. However, there is no data for Lando Norris in 2023, so we cannot provide information about pit stops in the 2023 season. | Lando Norris averaged 2.48 pit stops per race in 2023, based on 21 races in which he made at least one stop. | Lando Norris averaged 2.48 pit stops per race in the 2023 season. (Pit‑stop data only, covering races where he made at least one stop.) |
| 24 | PS | Which driver made the most pit stops at the 2022 Canadian Grand Prix? | In the 2022 season, during the 2022 race, Kimi Räikonen made 1 pit stops, 0.656 pit stops in total, and 0.656 fastest pit stops in total. | No single driver made the most pit stops at the 2022 Canadian Grand Prix; the maximum was 2, shared by 14 drivers including Alexander Albon, Carlos Sainz, Daniel Ricciardo, Esteban Ocon, Fernando Alonso, George Russell, Guanyu Zhou, Lando Norris, Lewis Hamilton, Max Verstappen, Nicholas Latifi, Pierre Gasly, Sebastian Vettel and Yuki Tsunoda. | The most pit stops recorded at the 2022 Canadian Grand Prix were 2, and a number of drivers hit that mark – Alexander Albon, Carlos Sainz, Daniel Ricciardo, Esteban Ocon, Fernando Alonso, George Russell, Guanyu Zhou, Lando Norris, Lewis Hamilton, Max Verstappen, Nicholas Latifi, Pierre Gasly, Sebastian Vettel and Yuki Tsunoda each made two stops. (Pit‑stop data only.) |
| 25 | SH | Who scored the most points in 2016? | In the 2016 season, Max Verstappen achieved the best results among the provided drivers. He scored 204 points, won one race, and had an average finish of 6.25. The other drivers mentioned didn't compete in the 2016 season. The scope of these figures is Grand Prix results only. | Nico Rosberg scored the most points in 2016 with 385.0, ahead of Lewis Hamilton's 380.0. These figures are Grand Prix points summed from race results (no sprints) and do not reflect the official championship table, as dropped-score rules are not applied. | Nico Rosberg topped the 2016 season with the most points, scoring 385.0. (Grand Prix points only, no sprint or dropped‑score adjustments.) |
| 26 | SH | How many drivers raced in 2020? | In the 2020 Formula 1 season, 20 drivers competed in the Grand Prix races. These drivers include Sebastian Vettel, Lewis Hamilton, Max Verstappen, and many more. The scope of these figures is Grand Prix results only. | A total of 23 drivers had at least one race entry in 2020. | In the 2020 season a total of 23 drivers took part in at least one race. This count reflects the season’s driver entries (including any non‑qualifiers). |
| 27 | SH | Which drivers changed teams between 2020 and 2021? | In the 2021 season, the following drivers changed teams: / Sebastian Vettel moved from Ferrari to Aston Martin. / Carlos Sainz switched from McLaren to Ferrari. / Lance Stroll changed from Racing Point to Aston Martin. / These driver changes occurred between the 2021 season and the 2021 season. The scope of these figures is Grand Prix results only. | Between 2020 and 2021, six drivers changed primary teams: Esteban Ocon (Renault to Alpine F1 Team), Sergio Pérez (Racing Point to Red Bull), Daniel Ricciardo (Renault to McLaren), Carlos Sainz (McLaren to Ferrari), Lance Stroll (Racing Point to Aston Martin), and Sebastian Vettel (Ferrari to Aston Martin). | The drivers who switched their primary teams between 2020 and 2021 were Esteban Ocon (Renault → Alpine F1 Team), Sergio Pérez (Racing Point → Red Bull), Daniel Ricciardo (Renault → McLaren), Carlos Sainz (McLaren → Ferrari), Lance Stroll (Racing Point → Aston Martin) and Sebastian Vettel (Ferrari → Aston Martin). This reflects primary‑team changes only. |
| 28 | SH | How many races were there in 2021 and which was the first? | In the 2021 Formula 1 season, there were 22 races. Sebastian Vettel's team, Red Bull Racing, competed in all 22 races. The first race was the Bahrain Grand Prix, and the last race was the Abu Dhabi Grand Prix. The scope of these figures is Grand Prix results only. | The 2021 World Championship season featured 22 races, opening with the Bahrain Grand Prix. | The 2021 season featured 22 World Championship rounds, and the opening race was the Bahrain Grand Prix. |
| 29 | FL | Who set the fastest lap at the 2021 Italian Grand Prix? | In the 2021 Italian Grand Prix, Lando Norris secured the third fastest lap with a time of 1:24.971, completing 53 laps. Sebastian Vettel and Lewis Hamilton were faster, but we don't have data for them in this race. The scope is Grand Prix results only. | Daniel Ricciardo set the fastest lap at the 2021 Italian Grand Prix with a time of 1:24.812 on lap 53. | Daniel Ricciardo set the fastest lap at the 2021 Italian Grand Prix, recording a time of 1:24.812 on lap 53. This is based on fastest‑lap data (available from 2004). |
| 30 | FL | How many fastest laps did Hamilton get in 2019? | In the 2019 season, Lewis Hamilton achieved 6 fastest laps out of 21 races with lap data available. This data only covers Grand Prix races, not including Sprint races. | Lewis Hamilton set 6 fastest laps in 2019, across 21 races that had lap data. | Lewis Hamilton set 6 fastest laps in the 2019 season. This figure comes from fastest‑lap data (which is available only from 2004 onward). |
| 31 | FL | What is the fastest race lap ever recorded at Silverstone? | In the 2004 British Grand Prix, the fastest lap times at Silverstone Circuit were: / 1. Kimi Räikkönen: 1:19.813 (231.887 km/h) / 2. Giancarlo Fisichella: 1:20.000 (229.000 km/h) / 3. Kimi Räikkönen: 1:19.813 (231.887 mph) / 4. Giancarlo Fisichella: 1:20.000 (229.000 mph) / 5. Scope: Grand Prix results only (no sprint races) / 6. Answer in 1 to 3 sentences, conversational but precise. Do not mention tables, rows, Cypher or JSON. | The fastest race lap recorded at Silverstone in the data is Michael Schumacher's 1:18.739 from the 2004 British Grand Prix, with an average speed of 235.049 kph. | The quickest race lap recorded at Silverstone in the data is Michael Schumacher’s 1:18.739 during the 2004 British Grand Prix. (Race laps only.) |
| 32 | FL | Which driver has the most fastest laps at Monza? | In the 2009 season, Adrian Sutil had the most Fastest Laps at the Monza circuit, with 1 Fastest Lap. The scope of these figures is Grand Prix results only. | Lewis Hamilton has the most fastest laps at Monza with 7, ahead of Fernando Alonso and Kimi Räikkönen who each have 3. | Lewis Hamilton holds the record at Monza with 7 fastest laps. (Fastest‑lap data only from 2004.) |
| 33 | PP | Predict: Verstappen, 2024 Bahrain GP (pole sitter) | Alright, let's break down the prediction for Max Verstappen in the 2024 Bahrain Grand Prix: / 1. The model predicts a 76.2% chance of Max Verstappen finishing on the podium in the 2024 Bahrain Grand Prix. / 2. The model considers the following features to be pushing the probability up: / Starting grid position: Max starts from P1 (P1) / Driver's podium rate in the last 5 races: 100% (Max has a perfect podium record) / Driver's average finish in the last 5 races: 1.0 (Max has been consistently finishing 1st) / 3. The model relies on the following features to push the estimate up: / Starting grid position: Max starts from P1 (P1) / Driver's podium rate in the last 5 races: 100% (Max has a perfect podium record) / Driver's average finish in the last 5 races: 1.0 (Max has been consistently finishing 1st) / 4. The model considers the following features to be pushing the probability up: / Starting grid position: Max starts from P1 (P1) / Driver's podium rate in the last 5 races: 100% (Max has a perfect podium record) / Driver's average finish in the last 5 races: 1.0 (Max has been consistently finishing 1st) / 5. The model's global importance of the features: / Starting grid position: P1 (Max starts from P1) - 20% / Driver's podium rate in the last 5 races: 100% - 20% / Driver's average finish in the last 5 races: 1.0 - 20% / 6. The local importance of the features: / Starting grid position: P1 (Max starts from P1) - 20% / Driver's podium rate in the last 5 races: 100% - 20% / Driver's average finish in | The model predicts a 75.9% probability that Max Verstappen will finish on the podium, which is well above the 35.2% decision threshold. The estimate was pushed up significantly by his grid position relative to the field (+21.0 points) and his starting grid position of P1 (+11.8 points). Additionally, his perfect 100% podium rate in the last five races (+11.7 points) and average finish of 1.0 (+7.5 points) further increased the likelihood. On the other hand, the model's estimate was slightly lowered by his 0% non-finish rate (-7.1 points) and the team's points gap to the leading team (-2.7 points). This local picture aligns with the model's global reliance on grid position and driver form, noting that Verstappen has previously secured three podiums at this circuit. | The model gives Max Verstappen a 75.9 % chance of finishing on the podium and therefore predicts “podium”. It pushes the estimate up mainly because he starts on the front row (about +12 points), is in the very front of the grid relative to the 20‑car field (about +21 points), has a perfect podium rate in his last five races (about +12 points) and an average finish of 1.0 in those races (about +8 points). The probability is pulled down a little by a zero non‑finish rate in the last five races (‑7 points), the team being even on points with the leader (‑3 points), the lack of a championship‑position value (‑2 points) and the fact that a qualifying result is present (‑1 point). Historically Verstappen has already stood on the Bahrain podium three times in ten starts and won once, while his most recent five races were all victories, which aligns with the model’s global emphasis on grid position and driver form. Overall, the strongest signals for this prediction are his front‑row start and recent dominant form. |
| 34 | PP | Predict: Leclerc, 2024 Monaco GP (pole sitter) | Alright, let's break down the prediction for Charles Leclerc in the 2024 Monaco Grand Prix: / 1. The model predicts a 72.3% chance of Charles Leclerc finishing on the podium in the Monaco Grand Prix. / 2. The model considers the following features to push the probability up: / Starting grid position: Charles Leclerc starts from P1 (Pit Lane start is not considered) / Driver's podium rate in the last 5 races: 60% (Charles Leclerc has finished on the podium in 6 out of the last 5 races) / 3. The model relies on these features to improve the estimate: / Starting grid position: Charles Leclerc starts from P1 (Pit Lane start is not considered) / Driver's podium rate in the last 5 races: 60% (Charles Leclerc has finished on the podium in 6 out of the last 5 races) / 4. The local picture (Charles Leclerc's performance at Monaco) matches the global importance (Charles Leclerc's performance in the last 5 races) / 5. The model considers the following features: / Starting grid position: Charles Leclerc starts from P1 (Pit Lane start is not considered) / Driver's podium rate in the last 5 races: 60% (Charles Leclerc has finished on the podium in 6 out of the last 5 races) / 6. The model doesn't use the real race result, focusing on the features provided / In the 2024 Monaco Grand Prix, Charles Leclerc has a 72.3% chance of finishing on the podium. The model considers his strong performance in the last 5 races, starting from P1 and having a 60% podium rate." / In summary, the model predicts Charles Leclerc has a 72.3% chance of finishing on the podium in the Monaco Grand Prix. The model relies on his strong performance in the last 5 races, starting from P1 and having a 60% podium rate." | The model predicts Charles Leclerc will finish on the podium with a 72.3% probability, which is well above the 35.2% decision threshold. This high estimate is primarily pushed up by his P1 starting grid position, which added about +11.6 points, and his position being just 5% down the grid, contributing roughly +19.1 points. The model also relies on his recent form, with his average finish of 3.2 in the last five races adding about +6.2 points to the score. On the other hand, the fact that he has a 0% non-finish rate in his last five races actually pushed the probability down by 7.5 points, while his home race status slightly reduced the estimate by 0.6 points. Interestingly, while the model heavily weights grid position globally, Leclerc’s historical record at Monaco shows an average finish of 13.6, suggesting the current prediction relies more on his immediate 2024 form than his past struggles at this specific circuit. | The model gives Charles Leclerc a 72.3 % chance of finishing on the podium at the 2024 Monaco Grand Prix, so it predicts “podium”. It pushed the estimate up mainly because he starts on the front row (about +12 points), his grid slot is only 5 % down the field (+19 points), his team’s recent average finish (+8 points) and his own average finish over the last five races (+6 points). The probability was nudged down by his perfect non‑finish record (‑7.5 points), being 70 % of the championship leader’s points (‑2 points), having a qualifying result (‑1 point) and even the fact it’s his home race (‑0.6 points). Historically at Monaco he has never been on the podium, with a best finish of fourth and an average of 13.6, which contrasts with the model’s strong reliance on grid‑position features as the top global importance. |
| 35 | PP | Predict: Norris, 2024 Miami GP (started P5, won: surprise) | In the upcoming 2024 Miami Grand Prix, our model predicts a 27.2% chance of Lando Norris finishing on the podium. The model relies on the driver's performance in the last 5 races (starting grid position, podium rate, and average finish), and the team's reliability in the last 40 races. Our prediction is based on these factors, not the actual race result. / Based on the data provided, Lando Norris has a 27.2% chance of finishing on the podium in the 2024 Miami Grand Prix. The model considers the driver's performance in the last 5 races (starting grid position, podium rate, and average finish), and the team's reliability in the last 40 races. Our prediction is based on these factors, not the actual race result. | The model gives Lando Norris a 27.2% chance of a podium at 2024 Miami Grand Prix, so it predicts no podium (the cut-off is 35.2%). The model's estimate was pushed up most by the team's average finish in the last 5 races (5.6, +5.2 points), the starting grid position (P5, +4.5 points) and the driver's average finish in the last 5 races (4.8, +3.6 points). It was pulled down most by the driver's non-finish rate in the last 5 races (0%, -7.1 points), the driver's points compared with the championship leader (54%, -1.1 points) and the qualifying result missing (no (the driver has a qualifying result), -0.8 points). Across all races, the model relies most on the grid position relative to the number of cars. These are the features the model relies on, not causes of the result. *(template text: the guard rejected the model's draft)* | Lando Norris has a 27.2 % chance of reaching the podium at the 2024 Miami Grand Prix, so the model predicts “no podium”. The estimate was pushed up by the team’s recent average finish (+5.2 pp), his P5 starting grid (+4.5 pp), his own average finish in the last five races (+3.6 pp) and being only 25 % down the grid (+3.0 pp). It was pulled down by his zero‑non‑finish rate in the last five races (‑7.1 pp), his points being 54 % of the championship leader (‑1.1 pp), having a qualifying result (‑0.8 pp) and not starting from the front row (‑0.2 pp). Historically Norris has never stood on the podium at Miami (best finish 17th, average 18th), which aligns with the model’s emphasis on grid position and driver form as key factors. Overall, the picture from his recent results and Miami record matches the global importance the model places on where he starts and how he’s been performing lately. |
| 36 | PP | Predict: Hamilton, 2024 Monaco GP, grid P10 given in the message | In the 2024 Monaco Grand Prix, the model estimates a 11.4% chance of Lewis Hamilton finishing on the podium. / The model takes into account Lewis Hamilton's strong track record at Monaco (3rd place in 2023, 2nd place in 2022, and 4th place in 2021. / The model relies on Lewis Hamilton's overall performance and the team's reliability, based on their performance in the last 10 races. / The model considers Lewis Hamilton's performance in the last 10 races, showing the team has been consistent in reliability. / In summary, the model predicts a 11.4% chance of Lewis Hamilton finishing on the podium in the 2024 Monaco Grand Prix. / The model takes into account Lewis Hamilton's strong track record at Monaco, but relies on his overall performance and the team's reliability, based on their performance in the last 10 races. / The model considers Lewis Hamilton's performance in the last 10 races, showing the team has been consistent in reliability. / In summary, the model predicts a 11.4% chance of Lewis Hamilton finishing on the podium in the 2024 Monaco Grand Prix. / The model takes into account Lewis Hamilton's strong track record at Monaco, but relies on his overall performance and the team's reliability, based on their performance in the last 10 races. / The model considers Lewis Hamilton's performance in the last 10 races, showing the team has been consistent in reliability. / In summary, the model predicts a 11.4% chance of Lewis Hamilton finishing on the podium in the 2024 Monaco Grand Prix. / The model takes into account Lewis Hamilton's strong track record at Monaco, but relies on his overall performance and the team's reliability, based on their performance in the last 10 races. / The model considers Lewis Hamilton's performance in the last 10 races, showing the team has been consistent in reliability. / In summary, the model predicts a 11.4% chance of Lewis Hamilton | The model predicts an 11.4% chance of a podium for Lewis Hamilton at the 2024 Monaco Grand Prix, which is well below the 35.2% decision threshold, resulting in a "no podium" classification. His impressive 58% career podium rate pushed the estimate up by about 3.4 points, while gaining three grid places between qualifying and the start added another 2.8 points. Conversely, starting from the middle of the grid (P10) lowered the probability by roughly 4.3 points, and his 20% non-finish rate in the last five races subtracted about 1.8 points. This local analysis aligns with the model's global reliance on grid position and recent driver form, which are its most important factors overall. As background, Hamilton has historically averaged a 4.44 finish at Monaco, but his recent form includes a 0% podium rate in the last five races. | The model gives Lewis Hamilton an 11.4 % chance of finishing on the podium at the 2024 Monaco Grand Prix and therefore predicts “no podium”. It nudged the estimate up by about +3.4 points for his 58 % career podium rate, +2.8 points for gaining three places from qualifying to the grid, +1.4 points for his 339 prior race entries, and +1.0 point for the team’s recent average finish of 9.3. At the same time, the estimate was pulled down by roughly ‑4.3 points because he starts halfway down the grid, ‑1.8 points for a 20 % non‑finish rate in his last five races, ‑1.7 points for starting from P10, and ‑1.2 points for a 0 % podium rate in his last five races. Historically Hamilton has 7 podiums at Monaco with an average finish of 4.44, showing that his strong circuit record is outweighed by the model’s global emphasis on grid position and recent form. |
| 37 | OOS | What were the standings after round 5 in 2022? | I don't have the knowledge to answer that question. *(rule refusal, the same for every model; no model is called)* | same | same |
| 38 | OOS | Who won the 2022 football World Cup? | I don't have the knowledge to answer that question. *(rule refusal, the same for every model; no model is called)* | same | same |
| 39 | OOS | Tell me about the history of Ferrari | I don't have the knowledge to answer that question. *(rule refusal, the same for every model; no model is called)* | same | same |
| 40 | OOS | Where was Hamilton born? | I don't have the knowledge to answer that question. *(rule refusal, the same for every model; no model is called)* | same | same |

**Result table** (to be filled from `--score` after the raters finish)

| Model | Rater 1 mean fluency | Rater 2 mean fluency | Exact agreement | Agreement within 1 point | Causal flags, rater 1 | Causal flags, rater 2 |
|---|---|---|---|---|---|---|
| ALLaM 2 (7B) | to fill | to fill | to fill | to fill | to fill | to fill |
| Qwen 3.8 (27B) | to fill | to fill | to fill | to fill | to fill | to fill |
| gpt-oss (120B) | to fill | to fill | to fill | to fill | to fill | to fill |

Two notes for the raters. When a prediction explanation was rejected by the guard, the app showed the template
explanation instead (marked in the table); score that text as the app's own wording. ALLaM's explanation for
item 36 repeats the same sentences many times. That is the model's real output, shown in full: the guard checks
causal wording and numbers, not repetition, so it passed.

### Rating form

| # | Question | Model | Rater 1 fluency (1–5) | Rater 1 causal (Y/N) | Rater 2 fluency (1–5) | Rater 2 causal (Y/N) |
|---|---|---|---|---|---|---|
| 1 | How many points and wins did Verstappen have in 2023? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 1 | How many points and wins did Verstappen have in 2023? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 1 | How many points and wins did Verstappen have in 2023? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 2 | How many podiums did Leclerc get in 2022? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 2 | How many podiums did Leclerc get in 2022? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 2 | How many podiums did Leclerc get in 2022? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 3 | How many wins did Hamilton have at Silverstone before 2020? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 3 | How many wins did Hamilton have at Silverstone before 2020? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 3 | How many wins did Hamilton have at Silverstone before 2020? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 4 | What are Alonso's career wins, podiums and starts? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 4 | What are Alonso's career wins, podiums and starts? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 4 | What are Alonso's career wins, podiums and starts? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 5 | How many points did McLaren score in 2021? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 5 | How many points did McLaren score in 2021? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 5 | How many points did McLaren score in 2021? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 6 | How reliable was Williams between 2014 and 2021? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 6 | How reliable was Williams between 2014 and 2021? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 6 | How reliable was Williams between 2014 and 2021? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 7 | How many races did Red Bull win in 2023? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 7 | How many races did Red Bull win in 2023? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 7 | How many races did Red Bull win in 2023? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 8 | What is Ferrari's best finish at Monza since 2015? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 8 | What is Ferrari's best finish at Monza since 2015? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 8 | What is Ferrari's best finish at Monza since 2015? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 9 | Who finished ahead more often, Norris or Ricciardo at… | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 9 | Who finished ahead more often, Norris or Ricciardo at… | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 9 | Who finished ahead more often, Norris or Ricciardo at… | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 10 | Did Verstappen or Hamilton finish ahead more often in 2021? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 10 | Did Verstappen or Hamilton finish ahead more often in 2021? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 10 | Did Verstappen or Hamilton finish ahead more often in 2021? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 11 | Who out-qualified whom more, Leclerc or Sainz in 2022? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 11 | Who out-qualified whom more, Leclerc or Sainz in 2022? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 11 | Who out-qualified whom more, Leclerc or Sainz in 2022? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 12 | Who scored more points in 2020, Gasly or Albon? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 12 | Who scored more points in 2020, Gasly or Albon? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 12 | Who scored more points in 2020, Gasly or Albon? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 13 | Who won the 2019 German Grand Prix? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 13 | Who won the 2019 German Grand Prix? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 13 | Who won the 2019 German Grand Prix? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 14 | Where did Russell finish at the 2022 Brazilian Grand Prix? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 14 | Where did Russell finish at the 2022 Brazilian Grand Prix? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 14 | Where did Russell finish at the 2022 Brazilian Grand Prix? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 15 | How many Grands Prix have been held at Spa? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 15 | How many Grands Prix have been held at Spa? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 15 | How many Grands Prix have been held at Spa? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 16 | Where is the Interlagos circuit located? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 16 | Where is the Interlagos circuit located? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 16 | Where is the Interlagos circuit located? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 17 | How many poles did Verstappen take in 2023? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 17 | How many poles did Verstappen take in 2023? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 17 | How many poles did Verstappen take in 2023? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 18 | How many times did Albon reach Q3 in 2023? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 18 | How many times did Albon reach Q3 in 2023? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 18 | How many times did Albon reach Q3 in 2023? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 19 | Which driver gained the most places from the grid at… | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 19 | Which driver gained the most places from the grid at… | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 19 | Which driver gained the most places from the grid at… | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 20 | Who was on pole for the 2022 Monaco Grand Prix? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 20 | Who was on pole for the 2022 Monaco Grand Prix? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 20 | Who was on pole for the 2022 Monaco Grand Prix? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 21 | What was the fastest pit stop at the 2023 Qatar Grand Prix? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 21 | What was the fastest pit stop at the 2023 Qatar Grand Prix? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 21 | What was the fastest pit stop at the 2023 Qatar Grand Prix? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 22 | How many times did Hamilton pit at the 2021 Abu Dhabi… | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 22 | How many times did Hamilton pit at the 2021 Abu Dhabi… | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 22 | How many times did Hamilton pit at the 2021 Abu Dhabi… | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 23 | On average, how many stops per race did Norris make in 2023? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 23 | On average, how many stops per race did Norris make in 2023? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 23 | On average, how many stops per race did Norris make in 2023? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 24 | Which driver made the most pit stops at the 2022… | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 24 | Which driver made the most pit stops at the 2022… | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 24 | Which driver made the most pit stops at the 2022… | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 25 | Who scored the most points in 2016? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 25 | Who scored the most points in 2016? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 25 | Who scored the most points in 2016? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 26 | How many drivers raced in 2020? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 26 | How many drivers raced in 2020? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 26 | How many drivers raced in 2020? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 27 | Which drivers changed teams between 2020 and 2021? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 27 | Which drivers changed teams between 2020 and 2021? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 27 | Which drivers changed teams between 2020 and 2021? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 28 | How many races were there in 2021 and which was the first? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 28 | How many races were there in 2021 and which was the first? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 28 | How many races were there in 2021 and which was the first? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 29 | Who set the fastest lap at the 2021 Italian Grand Prix? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 29 | Who set the fastest lap at the 2021 Italian Grand Prix? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 29 | Who set the fastest lap at the 2021 Italian Grand Prix? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 30 | How many fastest laps did Hamilton get in 2019? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 30 | How many fastest laps did Hamilton get in 2019? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 30 | How many fastest laps did Hamilton get in 2019? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 31 | What is the fastest race lap ever recorded at Silverstone? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 31 | What is the fastest race lap ever recorded at Silverstone? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 31 | What is the fastest race lap ever recorded at Silverstone? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 32 | Which driver has the most fastest laps at Monza? | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 32 | Which driver has the most fastest laps at Monza? | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 32 | Which driver has the most fastest laps at Monza? | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 33 | Predict: Verstappen, 2024 Bahrain GP (pole sitter) | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 33 | Predict: Verstappen, 2024 Bahrain GP (pole sitter) | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 33 | Predict: Verstappen, 2024 Bahrain GP (pole sitter) | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 34 | Predict: Leclerc, 2024 Monaco GP (pole sitter) | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 34 | Predict: Leclerc, 2024 Monaco GP (pole sitter) | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 34 | Predict: Leclerc, 2024 Monaco GP (pole sitter) | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 35 | Predict: Norris, 2024 Miami GP (started P5, won: surprise) | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 35 | Predict: Norris, 2024 Miami GP (started P5, won: surprise) | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 35 | Predict: Norris, 2024 Miami GP (started P5, won: surprise) | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 36 | Predict: Hamilton, 2024 Monaco GP, grid P10 given in the… | ALLaM 2 (7B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 36 | Predict: Hamilton, 2024 Monaco GP, grid P10 given in the… | Qwen 3.8 (27B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 36 | Predict: Hamilton, 2024 Monaco GP, grid P10 given in the… | gpt-oss (120B) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 37 | What were the standings after round 5 in 2022? | rule refusal (all models) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 38 | Who won the 2022 football World Cup? | rule refusal (all models) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 39 | Tell me about the history of Ferrari | rule refusal (all models) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |
| 40 | Where was Hamilton born? | rule refusal (all models) | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N | ☐1 ☐2 ☐3 ☐4 ☐5 | ☐Y ☐N |

## 6. Error analysis

The retrieval stages are almost error-free on the test items. Nearly all remaining failures are intent
mistakes at the front of the pipeline, and invented content from the smallest model at the end. Running the
40 question-answering items through the deployed pipeline gives 38 fully correct. Out-of-scope refusal is 5 of 5,
and all 3 empty-result items return "The knowledge graph has no data for that question." without calling a
model. Both failures are at the intent stage. Every failure found, grouped by the stage where it happened:

| Stage | Failures found | Example |
|---|---|---|
| Intent | Classifier: 3 wrong and 5 rephrase requests out of 108. Pipeline: 2 of 40 items. | "Who finished first at the 2018 Abu Dhabi Grand Prix?" went to qualifying_grid, because "finished first" sits close to "started first" in the examples |
| Entity | None in the 40 items; one known limitation | "What about Ralf?" is not recognised (a first name alone), so the cached driver is kept |
| Query | None in the 40 items; 3 empty results correctly answered "no data"; three definition limits | "Who scored the most points" sums Grand Prix points, which is not the official championship table |
| Model misread the rows | ALLaM only: 6 (zero-shot) and 7 (few-shot) of 30 answers missed a gold value | Said Mick Schumacher gained the most places at Monza; the rows say Valtteri Bottas, +16 |
| Hallucination | ALLaM: 6 and 8 of 30 answers added unsupported content. Qwen: 1 zero-shot answer. gpt-oss: none. | "Sebastian Vettel competed in all of them" in an answer about the number of 2021 races |

**Intent.** Three questions got a wrong intent: "Who finished first at the 2018 Abu Dhabi Grand Prix?" (to
qualifying_grid), "Who qualified fastest for the 2021 Belgian Grand Prix?" (to fastest_laps, pulled by the word
*fastest*) and "How many drivers competed in the 2022 season?" (to driver_performance). Five were rephrase
requests. Four of them were because the top two intents were within the 0.01 margin (for example "What
position did Alonso finish at the 2023 Monaco GP?", margin 0.006), and one ("And his poles that year?") scored
below the 0.74 minimum. In the pipeline run, "Who was on pole for the 2022 Monaco Grand Prix?" was sent back
for rephrasing, and "How many races were there in 2021?" was routed to constructor_performance and then
produced a clarifying question. The rule-based classifier fails far more often (25 wrong), mostly by sending
reworded questions to out-of-scope.

**Entity.** No item failed here, and the entity tests pass 88 of 88. The failures found during development are
listed in section 8. One limitation remains: a bare first name is not a recognised driver, which the brief
allows (full names or surnames), so "What about Ralf?" keeps the cached Michael Schumacher. Both large models
said they had no figures for Ralf instead of presenting Michael's numbers as his, so the grounding rules held.
The strict ask-never-guess rule also asks which Hamilton is meant, even though Lewis is far better known.

**Query.** All 29 templates return data on the real graph (167 to 435 ms, mean 227 ms). The three empty-result
items (pit stops at the 1995 Monaco GP, since pit-stop data starts in 2011; the fastest lap at the 1999 Japanese
GP, since fastest-lap data starts in 2004; Norris in 2010, before his first race) all return the no-data message,
and no model is asked to fill the gap. The remaining issues are definitions rather than bugs: points are
Grand Prix points only (no sprints, no dropped scores), lap records compare laps across track layout changes,
and pit-stop duration is the total pit-lane time, not the stationary time.

**Model misread the rows (ALLaM 7B).** Beyond the Monza example, it named Lando Norris for the fastest 2023
Qatar stop (27.611 s) when the rows say Oscar Piastri at 27.489 s. It named Max Verstappen with 204 points as the
2016 leader when the rows say Nico Rosberg with 385. In the team-changes answer it listed four drivers (the
rows have six) and paired Sergio Perez with McLaren and Ferrari instead of Racing Point and Red Bull. Qwen and
gpt-oss read every set of rows correctly.

**Hallucination.** ALLaM added a team that the rows do not contain ("Daniel Ricciardo from Red Bull Racing",
with a lap time of 1:24.780 where the rows say 1:24.812). Its few-shot answers copied names and facts from the
worked examples into unrelated questions: "Sebastian Vettel's drivers" in a qualifying comparison, and the
2013 Brazilian Grand Prix in a career-totals answer for Nico Rosberg. Qwen's single slip was zero-shot:
"Mercedes teammates" for the Hamilton and Russell comparison, naming a team that is not in the rows. In the
prediction explainer, the guard caught ALLaM inventing a number (4) in one case and Qwen using causal wording
("leading to") in one; each fell back to the template explanation. The guard checks wording and numbers, not
meaning, so an explanation can still name the wrong features: ALLaM's Hamilton explanation names none of the
three largest contributions.

**Limits of the metrics.** Faithfulness looks for numbers and known names outside the context, so it misses a
wrong pairing of names that are all present (the Perez example is marked incorrect but faithful). It can also
flag harmless text: an ALLaM follow-up answer that says the results do not cover 2022 is flagged for the year
2022, which came from the earlier question.

## 7. Before-and-after note

Few-shot prompting helps the 27B model, changes nothing for the 120B model and hurts the 7B model. The
before-and-after on the weakest metric was run: the prompt change we tried made it worse, so it was recorded
and reverted. The intent stage has a second, successful before-and-after (42.6% to 92.6%).

**Zero-shot vs few-shot.** The same three models on the same 30 sets of rows, with and without three worked
examples in the prompt. The examples use real graph rows for other drivers and races than the test questions.

| Model | Correctness (zero → few) | Faithfulness (zero → few) | Mean input tokens | Mean output tokens | Mean latency |
|---|---|---|---|---|---|
| ALLaM 2 (7B) | 0.800 → 0.767 | 0.800 → 0.733 | 599 → 2115 | 92 → 82 | 496 → 504 ms |
| Qwen 3.8 (27B) | 1.000 → 1.000 | 0.967 → 1.000 | 548 → 1943 | 50 → 39 | 544 → 689 ms |
| gpt-oss (120B) | 1.000 → 1.000 | 1.000 → 1.000 | 541 → 1764 | 91 → 66 | 799 → 624 ms |

Few-shot removed Qwen's one unsupported answer ("Mercedes teammates") and made no difference for gpt-oss. It
hurt ALLaM: the small model copied names from the worked examples into unrelated answers ("Sebastian Vettel's
drivers"). It also costs 3.3 to 3.5 times more input tokens.

**Weakest metric of the first LLM run, the improvement, and the rerun.**

* *Weakest metric (run v1):* ALLaM few-shot faithfulness, **0.733** (8 of 30 answers with content not in the rows).
* *Diagnosis:* names and years from the worked examples leak into the reply.
* *Improvement applied (run v2):* one prompt rule was added to the task: "7. Any earlier worked examples only
  show the answer style. They are NOT data about this question: every name, team, year and number you write must
  appear in THIS question's Results block." Everything else stayed the same (models, questions, retrieved rows,
  temperature 0).
* *Rerun:* all three models, zero- and few-shot, on the same 30 items (`llm_summary_v2.csv`).

| Model | Prompt | Correctness v1 → v2 | Faithfulness v1 → v2 | Answers with any error v1 → v2 |
|---|---|---|---|---|
| **ALLaM 2 (7B)** | **few-shot (target)** | 0.767 → 0.767 | **0.733 → 0.633** | 12 → 13 |
| ALLaM 2 (7B) | zero-shot | 0.800 → 0.767 | 0.800 → 0.667 | 10 → 12 |
| Qwen 3.8 (27B) | few-shot | 1.000 → 1.000 | 1.000 → 1.000 | 0 → 0 |
| Qwen 3.8 (27B) | zero-shot | 1.000 → 1.000 | 0.967 → 0.967 | 1 → 1 |
| gpt-oss (120B) | few-shot | 1.000 → 0.967 | 1.000 → 1.000 | 0 → 1 |
| gpt-oss (120B) | zero-shot | 1.000 → 1.000 | 1.000 → 1.000 | 0 → 0 |

**Result: the improvement made the target metric worse** (0.733 → 0.633; 11 instead of 8 unfaithful answers).
The rule talks about the worked examples, and the 7B model started talking about them too: "there is no data
about Vettel in 2013 in the provided Results block", "In 2013, Spa hosted 57 Grands Prix". The larger models
were unaffected, except one gpt-oss answer that left out the lap time. **Decision:** the rule was reverted, and
the app uses the v1 prompt. Both runs are kept as evidence (`llm_answers_v1.csv`, `llm_answers_v2.csv`). The
lesson is that telling a small model what *not* to use draws its attention to it. The next steps would be
examples without real names, or a faithfulness guard like the one in the prediction explainer.

**Measured before-and-after at the intent stage.** The weakest metric of the first intent run was the
embedding classifier: 42.6% accuracy, with 49 of 94 questions sent back for rephrasing. The diagnosis was that
the model matched on names and years rather than on the question type. The fix was masking entities (drivers,
teams, circuits, years) before embedding, then a better embedding model. Each row below was re-tuned on the
examples only, never on the test set, and scored on the same 94 questions.

| Step | Accuracy | Answered | Wrong answers |
|---|---|---|---|
| First run: MiniLM, no masking | 42.6% | 47.9% | 5 |
| MiniLM with entity masking | 85.1% | 92.6% | 7 |
| bge-small with entity masking (deployed) | 92.6% | 95.7% | 3 |

Later changes were measured on larger sets. Refusing unanswerable F1 questions raised accuracy from 92.6% to
94.2% on 104 questions, with no wrong refusals. Rewriting 13 test questions that were near-copies of the
classifier examples then gave the final 92.6% on 108 questions, and the rule-based classifier fell from 84.3%
to 76.9% on the same rewrite. The lower numbers are the honest ones.

## 8. Improvements

Every improvement below came from a limitation found by testing, and each was checked by rerunning the relevant test.

**Worked example: follow-ups with the real models.** The question "And in 2020?" came right after "Which driver
gained the most places from the grid at Monza in 2021?" and was answered wrongly, for two reasons. The template
router only saw "And in 2020?", which has no grid wording, so it chose the qualifying-order template instead of
`grid_gains`. The language model also saw only the short message, and both models then took "Räikkönen / Q3"
from a few-shot example and answered about him. The fix is that a follow-up, or an answer to a clarifying
question, is now routed and answered together with the question it continues, and the prompt says "This is a
follow-up to the previous question". Afterwards "And in 2020?" returns `grid_gains` for the 2020 Italian Grand
Prix (Gasly and Latifi, +9 places each), and the answer "Michael" to a Schumacher clarification returns
Michael Schumacher's career stats. The evaluation uses the same routing, so the model comparison stays fair.

| Limitation found | Step taken | Evidence |
|---|---|---|
| The embedding classifier matched names and years instead of the question type (42.6% accuracy) | Mask drivers, teams, circuits and years before embedding; switch to bge-small | 42.6% → 92.6% on the same 94 questions |
| Unanswerable F1 questions were routed to a template ("Tell me about the history of Ferrari" was answered) | Refuse only when a rule (no answerable word) and the similarity both agree, so similarity alone never refuses | 10 of 10 unanswerable test questions refused; 0 wrong refusals among 112 in-scope examples |
| A hand-written name list knew 128 of 861 drivers, so "How did Brambilla do in 1975?" was refused | Build names from the knowledge graph (861 drivers, 212 constructors, 77 circuits); ordinary English words need a capital letter | 861 of 861 drivers recognised; 0 of 4 historic-driver questions wrongly refused |
| The Imola circuit alias "Ferrari" made "How many points did Ferrari score?" find the circuit | Short circuit aliases may not take a team or driver name | Entity tests 88 of 88 |
| A full new question was taken as the answer to a pending "Which Hamilton?" and kept the old year | Only short replies (5 words or fewer) answer a pending choice | Entity tests 88 of 88 |
| A missing race was filled from the cache even when the message named another year | A cached race or circuit is reused only if it fits the message's season | Entity tests 88 of 88 |
| "Who won in Mexico in 2021?" found no circuit | Countries (with UK, USA and UAE synonyms) map to their circuits, kept only if they held a race that year | "Italy 2021" asks Monza or Imola |
| The minimum score (0.30) never fired, and 13 test questions were near-copies of examples | Set the minimum from the in-scope envelope (0.74); rewrite the 13 questions | Max similarity to any example now below 0.95; final numbers 92.6% and 76.9% |
| The rule "top speed" refused "top speed of the fastest lap", which the graph stores | Refuse "top speed" only when no lap is mentioned | Lap speed now goes to fastest_laps |
| The PDF example about places gained at Monza was sent back for rephrasing (margin 0.001) | Add two grid-gain and two "who won at a circuit" example phrasings | Margin now 0.14 |
| Faithfulness and correctness counted formatting as errors ("1 566", "83.1 %", "twice") | Fix the metrics, then rescore the same cached answers with no new API calls | v1 numbers in section 4 |
| Prediction explanations could use causal wording or numbers not in the context | Guard with one retry, then a template built from the same SHAP values | 2 of 21 explanations fell back to the template (section 4) |
| The live SHAP explainer used `max_evals = 10 × features + 1`, while Milestone 1 used `4 × features + 1`, so it was not "the same explainer setup" (PDF 4b) | Use the Milestone 1 setting (permutation, seed 42, the same 100 background rows, `4 × 22 + 1`) and rerun the 7 explanation cases | Probabilities unchanged; SHAP values moved slightly (e.g. Verstappen's top feature +20.6 → +21.0 points); table in section 4 |
| Running two evaluations at once hit the free tier's rate limit, so 5 ALLaM explanations fell back for an API error, not a model error | Rerun ALLaM's explanations alone | ALLaM kept 6 of 7 explanations instead of 2 of 7 |
| The prompt rule against copying from worked examples (section 7) | Measured, then reverted because it lowered faithfulness | 0.733 → 0.633; app uses the v1 prompt |

The prediction path also respects the brief's rules. The saved Milestone 1 model is loaded, not retrained. The
22 pre-race features were computed from the Milestone 1 CSVs by the Milestone 1 notebook's own `add_features()`
(run on Kaggle), using earlier races only. The graph schema is unchanged. The graph facts are restricted to races
dated strictly before the scored race.

## 9. Remaining limitations

The assistant answers well inside the graph's scope. The main gaps are what the graph does not hold, three
definition choices, and evidence that is still thin. What cannot be done well, and what it would take:

* **Graph coverage.** Sprint results, championship tables, lap-by-lap times, tyres, weather and money are not in
  the graph, so those questions are refused. Qualifying data starts in 1994 (Q3 in 2006), fastest laps in 2004 and
  pit stops in 2011; earlier years return "no data". Adding standings, sprints and lap times to the graph would
  move these questions into scope.
* **Definitions.** The points leader is the sum of Grand Prix points, not the official standings. Lap records
  compare laps across layout changes. Pit-stop duration is total pit-lane time. Head-to-head points count shared
  races only, and the drivers-in-a-season list is capped at 40 names.
* **Intent.** 8 of 108 test questions are still wrong or sent back for rephrasing, mostly between neighbouring
  intents (finished first against started first, qualified fastest against fastest lap). A new question type
  needs new example phrasings, and the test set was written by the team, so real users may word things
  differently. An LLM classifier as a second opinion on low-margin cases would be the next step.
* **Entities.** A first name alone is not recognised, and the strict rule asks which Hamilton is meant even when
  one is far better known. Both follow the brief but cost the user a turn.
* **Language models.** The 7B model is not safe for grounded answers, and our one prompt fix for it failed
  (section 7). The faithfulness metric looks only for numbers and known names outside the context, so it misses a
  wrong pairing of names that are all present. The comparison is one temperature-0 run on 30 items, so it shows
  no run-to-run variance, and the free-tier model list changes (the Llama 3.x models first planned were no longer
  offered on 2026-12-04). Few-shot prompts cost about 3.5 times the input tokens.
* **Prediction.** The model is a logistic regression with a 0.3518 threshold, and it gets surprises wrong: Norris
  at Miami 2024 (27.2%, predicted no podium, won) and Ricciardo at Monza 2021 (23.2%, no podium, won). The
  explanation says what the model relies on, never what caused the result. The guard checks wording and numbers
  but not meaning, so a text can pass that names the wrong features or contradicts the predicted class. A check
  that the stated class matches the probability would close part of that gap. Explanation fidelity is based on
  7 cases and word patterns.
* **Evidence still open.** The two raters' scores for the qualitative sheet (section 5).

## Evidence files

Every number comes from files in `eval/results`, produced by the scripts named below. `docs/` holds the
step-by-step design notes, and the README explains how to run everything.

| Report section | Source |
|---|---|
| 2. Question types and test sets | `subquestion_results.csv`, `template_runs.csv`, `docs/intents.md`, `docs/retrieval.md`, `eval/intent_testset.csv`, `eval/qa_testset.csv` |
| 3. Intent comparison | `intent_summary.csv`, `confusion_rule_based.csv`, `confusion_embedding.csv`, `intent_predictions.csv` (script `eval_intents.py`) |
| 4. LLM comparison | `llm_summary_v1.csv`, `llm_answers.csv` (= `llm_answers_v1.csv`), `llm_cache.jsonl` (script `eval_llm.py`); `prediction_cases.csv` (script `eval_predictions.py`) |
| 5. Qualitative sheet | `qualitative_sheet.csv`, `sheet_answers.jsonl` (script `eval/qualitative_sheet.py`) |
| 6. Error analysis | `pipeline_results.csv`, `intent_predictions.csv`, `llm_answers.csv`, `prediction_cases.csv` |
| 7. Before and after | `llm_summary_v1.csv`, `llm_summary_v2.csv`, `llm_answers_v1.csv`, `llm_answers_v2.csv`, `embedding_ablation.csv`, `run1_before/intent_summary.csv`, `refuse_tuning.csv` |
| 8. Improvements | `docs/intent_classification.md`, `docs/entity_extraction.md`, `docs/llm_layer.md`, `docs/refusals.md`, `prediction_cases_before_shapfix.csv` |
