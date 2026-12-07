# Step 6 – Podium prediction explainer (PDF Section 4)

Run: `.venv/Scripts/streamlit run app/streamlit_app.py` → **Prediction** view, or type
"Predict Norris at the 2024 Miami Grand Prix" in the **Chat** view.

| Part | Where |
|---|---|
| Saved model, threshold, SHAP background, global importance | `models/podium_model.joblib` (saved by the last cell of `formula1.ipynb`) |
| Pre-race features for every driver and race | `models/features.csv` (Milestone 1 `add_features()`, `shift(1)`, leakage-tested) |
| Prefill, validation, prediction, SHAP, graph facts, prompt, guard, log | `app/predictor.py` |
| Form and results (Streamlit) | `app/prediction_view.py`, `app/streamlit_app.py` |
| Evaluation (7 driver-and-race cases × 3 models) | `eval/eval_predictions.py` → `eval/results/prediction_cases.csv` |

## Model (no retraining)
The Milestone 1 Logistic Regression pipeline (median imputer + scaler + model) is loaded with
`joblib`. Nothing is fitted in the app. Threshold = 0.3518, the F1-best threshold on the Milestone 1
validation set. scikit-learn is pinned to 1.6.1, the version that saved the file.

## Pre-race features
These are the 22 Milestone 1 features. They come from the Milestone 1 CSVs, not from the graph.
Standings (`drv_pts_rel`, `drv_rank_before`, `con_pts_rel`) are rebuilt from the points of earlier
races. The graph schema is unchanged.

The form asks for the base values. The derived values are computed exactly as in
`add_features()`: `rel_grid`, `front_row`, `grid_minus_quali`, `quali_missing`, `is_pitlane`,
and the pit-lane `grid_eff`.

## Input modes
* **Chat:** driver, race, grid and qualifying position come from the message. The other fields are
  filled from that driver's row in `features.csv` (earlier races only), or with the model's
  median when no row exists. These fields are shown in gray until the user edits them.
* **Manual:** every field starts empty. You can also fill the form from any real driver and race.
* **Validation:** each field has a type (whole number, decimal, % or yes/no), a unit and help
  text. The valid range is the [min, max] of that feature over all rows of the Milestone 1 table.
  Rates use 0–100 %. One cross-check rejects a grid slot behind the last car.
* **Missing values:** a missing or out-of-range value is refused with a message, and no
  probability is shown. Some fields can be "not available", for example a debut driver with no
  form yet or a race with no qualifying data. Only those fields have a "not available" box, and
  ticking it sends NaN to the saved imputer, just like in Milestone 1.

## Explanation
1. **SHAP:** computed live with the Milestone 1 setup: permutation explainer, the same 100
   training rows as background, seed 42 and `max_evals = 10·F + 1`. Additivity is checked: the
   base value plus the sum of the contributions equals p.
2. **Graph facts:** `pre_driver_at_circuit`, `pre_driver_form` and `pre_constructor_reliability`,
   with `race.date < $beforeDate`. A second check in Python drops any row dated on or after the
   race. The actual result is shown in the UI only. It is never sent to the model or the LLM.
3. **Prompt contents:**
   * the probability, the class and the threshold
   * the top 4 up and top 4 down contributions, as values and percentage points
   * the Milestone 1 global SHAP ranking (features and groups)
   * the graph facts
4. **Guard:** it rejects causal wording ("caused", "due to", "led to", "thanks to" and similar)
   and any number that is not in the context. On a rejection there is one retry with the
   problems listed. If the retry also fails, the app uses a template explanation built from
   the same SHAP values.

Every run is logged to `logs/predictions.jsonl`. Each entry holds:
* the inputs and where each value came from
* the features, p, the class and the SHAP values
* the Cypher queries, the prompt and the explanation
* the guard findings, the model, the latency and the token counts
