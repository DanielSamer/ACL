# Graph-RAG Formula 1 Assistant (ACL Milestone 3)

A Formula 1 assistant that answers questions **only from the Milestone 2 Neo4j knowledge graph**, and
predicts and explains podium finishes with the **saved Milestone 1 model**. The language model only
turns retrieved facts into sentences; it never writes Cypher and never fills a gap.

Report: [`docs/report.docx`](docs/report.docx) (Word, the final version; [`docs/report.md`](docs/report.md) has the same text). Design notes per step are in [`docs/`](docs/).

## 1. Setup
```
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
```
Two private files go in the project root. Both are git-ignored and never committed:

| File | Content |
|---|---|
| `config.txt` | Neo4j credentials in the Milestone 2 format: `URI=`, `USERNAME=`, `PASSWORD=` (optional `DATABASE=`) |
| `.env` | `GROQ_API_KEY=...` (free key from console.groq.com; see `.env.example`) |

Without a Groq key the app still works: every answer is the direct reading of the retrieved rows, and
the interface shows "API connection error".

The Neo4j graph must be the Milestone 2 graph (51,113 nodes, 163,510 relationships), built with
`Create_kg.py`. Then build the name list once (read-only):
```
.venv/Scripts/python app/build_gazetteer.py
```

## 2. Run the application
```
.venv/Scripts/streamlit run app/streamlit_app.py
```
Two views:
* **Chat:** conversation history with clarifying questions, two chosen models side by side, the
  retrieval trace (intent, entities, Cypher and parameters, raw rows, subgraph) and the entity cache.
* **Prediction:** pre-filled from the chat, or entered manually with validated ranges. It shows the
  podium probability, the predicted class, the actual finish when known, the SHAP plot and the
  explanation.

A terminal version of the chat: `.venv/Scripts/python app/chat_cli.py`.

## 3. Run the evaluation (writes `eval/results/`)
| Script | What it produces |
|---|---|
| `eval/eval_intents.py` | Rule-based vs embedding intent classifier: accuracy, confusion matrices (108 questions) |
| `eval/test_entities.py --real --live` | Entity extraction, cache, follow-ups, clarifications (88 checks) |
| `eval/test_templates.py` | Cypher templates: rules, all templates on the graph, same numbers as Milestone 2, empty results (84 checks) |
| `eval/eval_llm.py --tag v2` | 3 LLMs × zero-shot / few-shot on the 40-item question-answering set |
| `eval/eval_predictions.py` | 7 driver-and-race prediction explanation cases |
| `eval/qualitative_sheet.py` | 40-item sheet for two raters (`--generate` creates missing answers, `--score` summarises) |

## 4. How the pre-race features are computed
The model uses 22 pre-race features: grid, qualifying, driver form, constructor form, standings before
the race, and context. They are **not** stored in the graph. They were computed **from the Milestone 1
CSVs by the Milestone 1 notebook's own `add_features()`**, with the same leakage rules: every rolling,
cumulative or standings feature uses `shift(1)`, so only races **before** the scored race count.
Standings are rebuilt from earlier race points, because the standings tables are post-race. The
notebook was run once on Kaggle, and it exported:
* `models/podium_model.joblib`: the logistic regression **with** its preprocessing (median imputer,
  scaler), the F1 threshold chosen on validation (0.3518), the feature list and the SHAP background
  sample (100 training rows)
* `models/features.csv`: the pre-race feature table, one row per driver per race (no race results)

The application **only loads** these files. It never fits or retrains a model. SHAP is computed live for
the scored row with the Milestone 1 setup: permutation explainer, the same 100 background rows,
seed 42, `max_evals = 4 × features + 1`. The graph facts in the explanation are restricted to races dated
**strictly before** the scored race.

## 5. The graph schema is unchanged
All labels, relationships and properties of the Milestone 2 schema are kept as they are. The application
only **reads** the graph (`MATCH … RETURN`, read-only sessions). Nothing is added to the graph; data
that is not in it (standings, sprints, lap times) is either refused in the chat or, for prediction
features, taken from the Milestone 1 feature table.

## 6. Which questions are refused
A question is refused with *"I don't have the knowledge to answer that question."*, with no retrieval
trace and the entity cache unchanged, when a **rule** shows the graph cannot answer it. Embedding
similarity alone never refuses. Full list with sources: [`docs/refusals.md`](docs/refusals.md).

| Refused | Examples |
|---|---|
| Not about Formula 1 | football, other sports, other motorsport series, recipes, general knowledge |
| Championship standings, sprint races | not in the knowledge graph (Milestone 2 left these tables out) |
| Lap-by-lap data | lap times on a given lap, laps led |
| Tyres, weather, money, overtakes, safety cars, penalties, upgrades, a car's top speed | in none of the dataset tables |
| Biography | birthplace, nationality, age (stored, but no question type answers them) |
| Opinions and personal life | "greatest driver ever", favourites, relationships |
| Other F1 questions the graph cannot answer | history, car design, regulations, owners, fans: refused when no "answerable" word appears **and** the question is not similar to any supported question |

Two other replies are **not** refusals:
* **"Please rephrase"** when the classifier is unsure.
* **"The knowledge graph has no data for that question"** when a supported question returns no rows,
  e.g. pit stops before 2011, fastest laps before 2004, qualifying before 1994.
