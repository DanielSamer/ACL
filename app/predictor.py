"""Step 6 - podium prediction explainer (PDF Section 4).

    prefill (chat) | manual form -> validate() -> to_features() -> predict() -> explain_shap()
                                 -> graph_facts() (races strictly BEFORE the scored race)
                                 -> explanation prompt -> LLM -> guard (no causal words, no new numbers)

* The model is the SAVED Milestone 1 model (models/podium_model.joblib): Logistic Regression
  with its imputer and scaler in one pipeline, plus the F1 threshold chosen on validation.
  Nothing is fitted here.
* Pre-race features come from models/features.csv: the Milestone 1 feature table, built from the
  Milestone 1 CSVs with shift(1) (only earlier races), leakage-tested in the notebook. Standings
  live there, not in the graph. The graph schema is not changed.
* SHAP is computed live for the scored row with the Milestone 1 setup: permutation explainer,
  the same 100 training rows as background, seed 42, max_evals = 4 * n_features + 1
  (exactly the Milestone 1 notebook's SHAP cell).
"""
import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MODEL_PATH = os.path.join(ROOT, "models", "podium_model.joblib")
FEATURES_PATH = os.path.join(ROOT, "models", "features.csv")
LOG_PATH = os.path.join(ROOT, "logs", "predictions.jsonl")


# ============================================================================ the saved model
@lru_cache(maxsize=1)
def bundle() -> dict:
    import joblib
    b = joblib.load(MODEL_PATH)
    pipe = b["model"]
    assert list(pipe.feature_names_in_) == list(b["features"]), "feature order differs from the saved model"
    b["imputer_median"] = dict(zip(b["features"], pipe.named_steps["simpleimputer"].statistics_))
    return b


@lru_cache(maxsize=1)
def feature_table() -> pd.DataFrame:
    return pd.read_csv(FEATURES_PATH, parse_dates=["date"])


def features() -> list:
    return list(bundle()["features"])


def threshold() -> float:
    return float(bundle()["threshold"])


# ============================================================================ the input form
@dataclass
class Field:
    name: str             # input name (a model feature, or grid / pit_lane / no_quali)
    label: str            # what the fan sees
    unit: str             # shown after the label
    kind: str             # int | float | pct (0-100 in the form, 0-1 in the model) | bool
    help: str
    group: str
    unknown: str = ""     # if set, the field may be marked 'not available' (-> the model's median),
                          # with this text explaining when that happens


# Source: the feature definitions in add_features() of the Milestone 1 notebook (formula1.ipynb).
FIELDS = [
    Field("grid", "Starting grid position", "P", "int",
          "Grid slot the driver starts from (1 = pole). Taken from the official starting grid, "
          "so it already includes grid penalties.", "Grid"),
    Field("pit_lane", "Starts from the pit lane", "", "bool",
          "Tick if the driver starts from the pit lane. The model then counts the start as one "
          "slot behind the last car on the grid.", "Grid"),
    Field("field_size", "Cars in the race", "cars", "int",
          "Number of drivers entered in the race. Used to turn the grid slot into a relative "
          "position (P10 of 20 cars is different from P10 of 30).", "Grid"),
    Field("quali_pos", "Qualifying position", "P", "int",
          "Final qualifying classification (before any grid penalties).", "Qualifying",
          unknown="no qualifying result (e.g. qualifying data does not exist for that era)"),
    Field("q1_gap_pct", "Q1 gap to the fastest Q1 lap", "%", "float",
          "How much slower the driver's Q1 lap was than the fastest Q1 lap, in percent "
          "(0 = fastest).", "Qualifying",
          unknown="no Q1 time was recorded"),
    Field("drv_podium_rate", "Driver podium rate, last 5 races", "%", "pct",
          "Share of the driver's previous 5 races that ended on the podium.", "Driver form",
          unknown="the driver has no earlier race"),
    Field("drv_avg_finish", "Driver average finish, last 5 races", "position", "float",
          "Average finishing position over the driver's previous 5 races (lower is better).",
          "Driver form", unknown="the driver has no earlier race"),
    Field("drv_dnf_rate", "Driver non-finish rate, last 5 races", "%", "pct",
          "Share of the driver's previous 5 races that the driver did not finish.", "Driver form",
          unknown="the driver has no earlier race"),
    Field("drv_races_before", "Driver's earlier F1 race entries", "races", "int",
          "How many Grand Prix entries the driver had before this race (experience).", "Driver form"),
    Field("drv_career_podium_rate", "Driver career podium rate", "%", "pct",
          "Share of all the driver's earlier races that ended on the podium.", "Driver form",
          unknown="the driver has no earlier race"),
    Field("con_podium_rate", "Team podium rate, last 5 races", "%", "pct",
          "Average share of the team's cars on the podium over its previous 5 races.", "Team form",
          unknown="the team has no earlier race"),
    Field("con_avg_finish", "Team average finish, last 5 races", "position", "float",
          "Average finishing position of the team's cars over its previous 5 races.", "Team form",
          unknown="the team has no earlier race"),
    Field("con_mech_dnf_rate", "Team mechanical failure rate, last 10 races", "%", "pct",
          "Share of the team's cars that retired with a mechanical problem in its previous "
          "10 races.", "Team form", unknown="the team has no earlier race"),
    Field("drv_pts_rel", "Driver points vs. championship leader", "%", "pct",
          "Driver's points this season before the race, as a share of the leader's points "
          "(100 = leading). 0 at the first round.", "Standings"),
    Field("drv_rank_before", "Driver championship position before the race", "P", "int",
          "Driver's place in the standings before this race, rebuilt from earlier race points.",
          "Standings", unknown="nobody has scored points yet this season (first round)"),
    Field("con_pts_rel", "Team points vs. leading team", "%", "pct",
          "Team's points this season before the race, as a share of the leading team's points "
          "(100 = leading). 0 at the first round.", "Standings"),
    Field("round", "Round of the season", "round", "int",
          "Which race of the season this is (1 = season opener).", "Race"),
    Field("home", "Home race for the driver", "", "bool",
          "Tick if the race is in the driver's home country.", "Race",
          unknown="the driver's nationality could not be matched to a country"),
]
FIELD_BY_NAME = {f.name: f for f in FIELDS}
GROUP_ORDER = ["Grid", "Qualifying", "Driver form", "Team form", "Standings", "Race"]

# Plain names of the MODEL features (used in the SHAP plot and the explanation prompt).
FEATURE_NAMES = {
    "grid_eff": "starting grid position",
    "is_pitlane": "pit-lane start",
    "rel_grid": "grid position relative to the number of cars",
    "front_row": "front-row start",
    "quali_pos": "qualifying position",
    "quali_missing": "qualifying result missing",
    "grid_minus_quali": "places lost or gained between qualifying and the grid",
    "q1_gap_pct": "Q1 gap to the fastest lap",
    "drv_podium_rate": "driver's podium rate in the last 5 races",
    "drv_avg_finish": "driver's average finish in the last 5 races",
    "drv_dnf_rate": "driver's non-finish rate in the last 5 races",
    "drv_races_before": "driver's experience (earlier race entries)",
    "drv_career_podium_rate": "driver's career podium rate",
    "con_podium_rate": "team's podium rate in the last 5 races",
    "con_avg_finish": "team's average finish in the last 5 races",
    "con_mech_dnf_rate": "team's mechanical failure rate in the last 10 races",
    "drv_pts_rel": "driver's points compared with the championship leader",
    "drv_rank_before": "driver's championship position before the race",
    "con_pts_rel": "team's points compared with the leading team",
    "field_size": "number of cars in the race",
    "round": "round of the season",
    "home": "home race",
}
BINARY_TEXT = {      # model value 0 / 1 -> what it means
    "is_pitlane": ("no (starts from the grid)", "yes (starts from the pit lane)"),
    "front_row": ("no (not on the front row)", "yes (starts on the front row)"),
    "quali_missing": ("no (the driver has a qualifying result)", "yes (no qualifying result)"),
    "home": ("no (not the driver's home race)", "yes (the driver's home race)"),
}
GROUP_NAMES = {"grid": "grid position", "qualifying": "qualifying", "driver_form": "driver form",
               "constructor_form": "team form", "standings": "championship standings",
               "context": "race context"}


@lru_cache(maxsize=1)
def ranges() -> dict:
    """Valid range of each form field: [min, max] over ALL rows of the Milestone 1 feature table
    (1950-2024), in form units. Rates are 0-100 %. The grid excludes pit-lane starts."""
    t = feature_table()
    out = {}
    for f in FIELDS:
        if f.kind == "bool":
            continue
        if f.name == "grid":
            s = t.loc[t.is_pitlane == 0, "grid_eff"]
        else:
            s = t[f.name]
        lo, hi = float(s.min()), float(s.max())
        if f.kind == "pct":
            lo, hi = 0.0, 100.0
        if f.kind == "int":
            lo, hi = math.floor(lo), math.ceil(hi)
        out[f.name] = (lo, hi)
    return out


def default_values() -> dict:
    """Form defaults when there is no data: the model's own imputation values (training medians)."""
    med = bundle()["imputer_median"]
    out = {}
    for f in FIELDS:
        if f.name == "grid":
            v = med["grid_eff"]
        elif f.name == "pit_lane":
            v = 0
        else:
            v = med[f.name]
        out[f.name] = _to_form(f, v)
    return out


def _to_form(f: Field, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if f.kind == "bool":
        return bool(round(float(v)))
    if f.kind == "pct":
        return round(float(v) * 100, 2)
    if f.kind == "int":
        return int(round(float(v)))
    return round(float(v), 3)


# ============================================================================ prefill
@dataclass
class FormState:
    """What the prediction view shows: one value per field, whether it is marked 'not available',
    and where it came from: 'message' (the user said it), 'data' (Milestone 1 feature table,
    races before this one), 'default' (model median). data / default are shown in gray."""
    values: dict
    unknown: dict
    source: dict
    driver_id: int | None = None
    race_id: int | None = None
    constructor_id: int | None = None
    notes: list = field(default_factory=list)


def empty_form() -> FormState:
    """Manual mode: nothing filled in. Every value must be typed (or marked 'not available')."""
    return FormState({f.name: (False if f.kind == "bool" else None) for f in FIELDS},
                     {f.name: False for f in FIELDS}, {f.name: "user" for f in FIELDS})


def prefill(driver_id=None, race_id=None, grid=None, quali_pos=None) -> FormState:
    """Chat mode: values from the message win; the rest comes from the Milestone 1 feature row of
    that driver at that race (computed from earlier races only), else the model's default."""
    defaults = default_values()
    vals, unk, src = dict(defaults), {f.name: False for f in FIELDS}, {f.name: "default" for f in FIELDS}
    st = FormState(vals, unk, src, driver_id, race_id)
    row = None
    if driver_id is not None and race_id is not None:
        t = feature_table()
        m = t[(t.driverId == driver_id) & (t.raceId == race_id)]
        if len(m):
            row = m.iloc[0]
            st.constructor_id = int(row.constructorId)
        else:
            st.notes.append("This driver has no entry for this race in the Milestone 1 tables, "
                            "so every value is a default. Please check and edit them.")
    if row is not None:
        for f in FIELDS:
            if f.name == "grid":
                v = None if row.is_pitlane == 1 else row.grid_eff
            elif f.name == "pit_lane":
                v = row.is_pitlane
            else:
                v = row[f.name]
            fv = _to_form(f, v)
            if fv is None:
                if f.unknown:
                    unk[f.name] = True
                src[f.name] = "data"
            else:
                vals[f.name], src[f.name] = fv, "data"
    elif race_id is not None:                       # race known, driver row missing: race context
        t = feature_table()
        r = t[t.raceId == race_id]
        if len(r):
            vals["field_size"], src["field_size"] = int(r.field_size.iloc[0]), "data"
            vals["round"], src["round"] = int(r["round"].iloc[0]), "data"
    if grid is not None:
        vals["grid"], vals["pit_lane"] = int(grid), False
        src["grid"] = src["pit_lane"] = "message"
    if quali_pos is not None:
        vals["quali_pos"], unk["quali_pos"], src["quali_pos"] = int(quali_pos), False, "message"
    return st


# ============================================================================ validation
def validate(values: dict, unknown: dict) -> list:
    """Returns a list of clear error messages. Empty list = the row can be scored."""
    errs, rg = [], ranges()
    for f in FIELDS:
        v = values.get(f.name)
        if f.kind == "bool":
            continue
        if f.name == "grid" and values.get("pit_lane"):
            continue                                           # pit-lane start: no grid slot
        if f.name == "q1_gap_pct" and unknown.get("quali_pos"):
            continue                                           # no qualifying -> no Q1 gap
        if unknown.get(f.name):
            if not f.unknown:
                errs.append(f"{f.label}: this value is required.")
            continue
        if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
            errs.append(f"{f.label}: please enter a value"
                        + (" or tick 'not available'." if f.unknown else "."))
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            errs.append(f"{f.label}: '{v}' is not a number.")
            continue
        lo, hi = rg[f.name]
        if f.kind == "int" and x != int(x):
            errs.append(f"{f.label}: must be a whole number.")
            continue
        if not lo <= x <= hi:
            unit = "%" if f.kind == "pct" else ""
            errs.append(f"{f.label}: must be between {_fmt(lo)}{unit} and {_fmt(hi)}{unit} "
                        f"(the range seen in the data); got {_fmt(x)}{unit}.")
    # cross-field checks
    g, n = values.get("grid"), values.get("field_size")
    if not values.get("pit_lane") and not errs and g is not None and n is not None and g > n:
        errs.append(f"Starting grid position: P{int(g)} is behind the last car "
                    f"({int(n)} cars in the race).")
    return errs


def _fmt(x):
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def to_features(values: dict, unknown: dict) -> pd.DataFrame:
    """Form values -> the exact model row (derived features computed like add_features())."""
    def get(name):
        f = FIELD_BY_NAME[name]
        if unknown.get(name):
            return np.nan
        v = values.get(name)
        if v is None:
            return np.nan
        return float(v) / 100 if f.kind == "pct" else float(v)

    n = float(values["field_size"])
    pit = bool(values.get("pit_lane"))
    grid_eff = n + 1 if pit else float(values["grid"])
    no_quali = bool(unknown.get("quali_pos"))
    quali = np.nan if no_quali else float(values["quali_pos"])
    row = {
        "grid_eff": grid_eff, "is_pitlane": float(pit), "rel_grid": grid_eff / n,
        "front_row": float(grid_eff <= 2),
        "quali_pos": quali, "quali_missing": float(no_quali),
        "grid_minus_quali": grid_eff - quali,
        "q1_gap_pct": np.nan if no_quali else get("q1_gap_pct"),
        "field_size": n,
        "home": np.nan if unknown.get("home") else float(bool(values.get("home"))),
    }
    for name in ("drv_podium_rate", "drv_avg_finish", "drv_dnf_rate", "drv_races_before",
                 "drv_career_podium_rate", "con_podium_rate", "con_avg_finish", "con_mech_dnf_rate",
                 "drv_pts_rel", "drv_rank_before", "con_pts_rel", "round"):
        row[name] = get(name)
    return pd.DataFrame([row], columns=features())


# ============================================================================ prediction + SHAP
def predict(X: pd.DataFrame) -> dict:
    p = float(bundle()["model"].predict_proba(X)[0, 1])
    return {"probability": p, "threshold": threshold(), "podium": p >= threshold()}


@lru_cache(maxsize=1)
def _explainer():
    import shap
    feats = features()
    model = bundle()["model"]
    fn = lambda Z: model.predict_proba(pd.DataFrame(Z, columns=feats))[:, 1]   # noqa: E731
    return shap.Explainer(fn, bundle()["shap_background"][feats], algorithm="permutation", seed=42)


def explain_shap(X: pd.DataFrame) -> dict:
    """Live local SHAP for the scored row (Milestone 1 setup). Contributions are in probability
    units: base + sum(contributions) = predicted probability."""
    feats = features()
    sv = _explainer()(X[feats], max_evals=4 * len(feats) + 1)     # as in Milestone 1 (cell X2)
    contrib = pd.Series(sv.values[0], index=feats)
    base = float(np.ravel(sv.base_values)[0])
    p = float(bundle()["model"].predict_proba(X)[0, 1])
    groups = {g: float(contrib[fs].sum()) for g, fs in bundle()["feature_groups"].items()}
    return {"base": base, "contrib": contrib, "groups": groups,
            "additivity_gap": abs(base + contrib.sum() - p)}


def feature_value_text(name: str, v) -> str:
    """A model feature value in fan-readable form (also used in the prompt)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "not available"
    if name in BINARY_TEXT:                          # spelled out: no double negatives
        return BINARY_TEXT[name][int(v >= 0.5)]
    if name in ("grid_eff", "quali_pos", "drv_rank_before"):
        return f"P{int(round(v))}"
    if name in ("drv_podium_rate", "drv_dnf_rate", "drv_career_podium_rate", "con_podium_rate",
                "con_mech_dnf_rate", "drv_pts_rel", "con_pts_rel"):
        return f"{v * 100:.0f}%"
    if name == "rel_grid":
        return f"{v * 100:.0f}% of the way down the grid"
    if name == "q1_gap_pct":
        return f"{v:.2f}%"
    if name == "grid_minus_quali":
        return f"{int(round(v)):+d} places"
    if name in ("drv_avg_finish", "con_avg_finish"):
        return f"{v:.1f}"
    return f"{int(round(v))}"


# ============================================================================ graph facts
def race_info(race_id: int) -> dict | None:
    """Name, date and circuit of a race (gazetteer, built from the graph)."""
    g = _gazetteer()
    r = g.races.get(race_id) if g else None
    if r is None:
        return None
    return {"race": g.race_label(r), "date": r["date"], "circuit_id": r["circuit_id"],
            "year": r["year"], "round": r["round"]}


@lru_cache(maxsize=1)
def _gazetteer():
    from gazetteer import Gazetteer
    try:
        return Gazetteer.load()
    except Exception:
        return None


def driver_name(driver_id) -> str | None:
    g = _gazetteer()
    if g is None or driver_id not in g.drivers:
        return None
    d = g.drivers[driver_id]
    return f'{d["forename"]} {d["surname"]}'


def constructor_name(cid) -> str | None:
    g = _gazetteer()
    return g.constructors[cid]["name"] if g is not None and cid in g.constructors else None


PRE_RACE_TEMPLATES = ("pre_driver_at_circuit", "pre_driver_form", "pre_constructor_reliability")


def graph_facts(retriever, driver_id, race_id, constructor_id=None) -> tuple[list, list]:
    """Pre-race facts from the graph, ONLY races strictly before the scored race.
    Returns (facts, trace). Each fact = {template, description, scope, rows}."""
    info = race_info(race_id) if race_id is not None else None
    if retriever is None or driver_id is None or info is None:
        return [], []
    before = info["date"]
    if constructor_id is None:                 # team the driver entered with (known pre-race)
        r = retriever.run_template("race_entry_team", {"raceId": race_id, "driverId": driver_id})
        if r.rows:
            constructor_id = r.rows[0]["ConstructorId"]
    params = {"driverId": driver_id, "circuitId": info["circuit_id"], "beforeDate": before,
              "constructorId": constructor_id}
    facts, trace = [], []
    for tid in PRE_RACE_TEMPLATES:
        if tid == "pre_constructor_reliability" and constructor_id is None:
            continue
        from templates import TEMPLATES
        res = retriever.run_template(tid, {k: params[k] for k in TEMPLATES[tid].params})
        trace.append({"template": tid, "cypher": res.cypher, "params": res.params,
                      "rows": res.rows, "latency_ms": round(res.latency_ms, 1)})
        rows = [r for r in res.rows if _strictly_before(r, before)]
        if rows:
            facts.append({"template": tid, "description": res.description, "scope": res.scope,
                          "rows": rows})
    return facts, trace


def _strictly_before(row: dict, before: str) -> bool:
    """Leakage guard on top of the Cypher filter: every date in a fact row must be < race date."""
    for k in ("Date", "To_Date"):
        if row.get(k) is not None and str(row[k])[:10] >= before:
            return False
    return True


def actual_result(retriever, driver_id, race_id) -> dict | None:
    """The real finish, shown in the UI after the prediction. NEVER sent to the model or the LLM."""
    if retriever is None or driver_id is None or race_id is None:
        return None
    r = retriever.run_template("driver_race_result", {"raceId": race_id, "driverId": driver_id})
    return r.rows[0] if r.rows else None


# ============================================================================ explanation (LLM)
PERSONA = (
    "You are PitWall, the race-data analyst of a Formula 1 team. You explain what a podium "
    "prediction model says to fans who are not data scientists, in a friendly, clear way. You only "
    "use the facts you are given; you never use your own memory of Formula 1."
)

TASK = """Explain this prediction to a Formula 1 fan in 4 to 6 short sentences.
Rules:
1. Start with the probability and the predicted class (podium or no podium).
2. Name the features that pushed the probability UP and those that pushed it DOWN, with roughly how
   much (use the percentage points given, e.g. "about +12 points").
3. Contributions are NOT causes. Say "the model relies on ..." or "... pushed the model's estimate
   up". Never say that a feature caused, led to, resulted in, or is the reason for a podium.
4. You may add one or two of the pre-race facts from the knowledge graph as background, and say
   whether the local picture matches the global importance from Milestone 1.
5. Use only the features, values, numbers and facts in the context. Do not invent anything, and do
   not mention the real race result (it is not given to you).
6. No tables, no bullet lists, no mention of SHAP, JSON or code."""


def build_context(driver, race, values_X, pred, shap_out, facts, top_k=4) -> dict:
    contrib = shap_out["contrib"]
    order = contrib.abs().sort_values(ascending=False).index
    def item(f):
        return {"feature": FEATURE_NAMES[f],
                "value": feature_value_text(f, float(values_X[f].iloc[0])),
                "contribution": f"{contrib[f] * 100:+.1f} percentage points"}
    up = [item(f) for f in order if contrib[f] > 0.0005][:top_k]
    down = [item(f) for f in order if contrib[f] < -0.0005][:top_k]
    gi = bundle()["global_importance"]
    glob = [FEATURE_NAMES[f] for f in gi["shap"].sort_values(ascending=False).index[:5]] \
        if gi.get("shap") is not None else []
    gglob = [GROUP_NAMES.get(g, g) for g in gi["grouped_shap"].sort_values(ascending=False).index[:3]] \
        if gi.get("grouped_shap") is not None else []
    return {
        "driver": driver or "the driver (not named)",
        "race": race or "the race (not named)",
        "prediction": {
            "podium_probability": f"{pred['probability'] * 100:.1f}%",
            "decision_threshold": f"{pred['threshold'] * 100:.1f}%",
            "predicted_class": "podium" if pred["podium"] else "no podium",
            "average_model_probability": f"{shap_out['base'] * 100:.1f}%",
        },
        "all_feature_values": {FEATURE_NAMES[f]: feature_value_text(f, float(values_X[f].iloc[0]))
                               for f in features()},
        "pushed_probability_up": up,
        "pushed_probability_down": down,
        "milestone1_global_importance": {
            "most_relied_on_features_overall": glob,
            "most_relied_on_feature_groups_overall": gglob,
        },
        "pre_race_knowledge_graph_facts": [{"what": f["description"], "scope": f["scope"],
                                            "rows": f["rows"]} for f in facts],
    }


def build_messages(context: dict) -> list:
    return [{"role": "system", "content": PERSONA},
            {"role": "user", "content": "CONTEXT\n" + json.dumps(context, ensure_ascii=False, indent=1)
             + "\n\nTASK\n" + TASK}]


CAUSAL_RE = re.compile(
    r"\b(caus(e|es|ed|ing)|because of|due to|led to|leads? to|lead(ing)? to|result(s|ed)? in|"
    r"thanks to|responsible for|the reason (for|why)|reason he|reason she|guarantee[sd]?|"
    r"made (him|her|them) (finish|win))\b", re.I)
NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")


def check_explanation(text: str, context: dict) -> list:
    """Guard: returns the problems found (empty = OK).
    * causal wording is not allowed (PDF 4c: the model relies on a feature, it is not a cause)
    * every number in the text must come from the context (rounding allowed)"""
    problems = []
    m = CAUSAL_RE.search(text)
    if m:
        problems.append(f"causal wording: '{m.group(0)}'")
    allowed = [float(x) for x in NUM_RE.findall(json.dumps(context, ensure_ascii=False))]
    allowed += [a * 100 for a in allowed if 0 < abs(a) <= 1]   # 0.925 written as 92.5%
    allowed += [1, 2, 3, 5, 10, 100]                       # 'top 3', 'last 5 races', 'P1'
    for tok in NUM_RE.findall(text):
        n = abs(float(tok))
        if not any(abs(n - abs(a)) <= max(0.51, 0.05 * abs(a)) for a in allowed):
            problems.append(f"number not in the context: {tok}")
    return problems


def fallback_explanation(context: dict) -> str:
    """Template explanation from the same facts (used when the LLM fails or the guard rejects it)."""
    p = context["prediction"]
    s = [f"The model gives {context['driver']} a {p['podium_probability']} chance of a podium at "
         f"{context['race']}, so it predicts {p['predicted_class']} (the cut-off is "
         f"{p['decision_threshold']})."]
    if context["pushed_probability_up"]:
        s.append("The model's estimate was pushed up most by " + _join(context["pushed_probability_up"]) + ".")
    if context["pushed_probability_down"]:
        s.append("It was pulled down most by " + _join(context["pushed_probability_down"]) + ".")
    g = context["milestone1_global_importance"]["most_relied_on_features_overall"]
    if g:
        s.append(f"Across all races, the model relies most on the {g[0]}.")
    s.append("These are the features the model relies on, not causes of the result.")
    return " ".join(s)


def _join(items):
    parts = [f"the {i['feature']} ({i['value']}, {i['contribution'].replace(' percentage points', ' points')})"
             for i in items[:3]]
    return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]


@dataclass
class Explanation:
    text: str
    source: str                   # llm | fallback
    model: str
    problems: list = field(default_factory=list)   # guard findings on the rejected LLM text
    error: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    messages: list = field(default_factory=list)
    rejected_text: str = ""


def explain_text(context: dict, model: str) -> Explanation:
    """LLM explanation with the guard. One retry with the guard's findings, then the template."""
    from llm import LLMError, chat
    msgs = build_messages(context)
    total_ms, rejected, problems = 0.0, "", []
    for attempt in range(2):
        try:
            out = chat(model, msgs, max_tokens=500)
        except LLMError as e:
            return Explanation(fallback_explanation(context), "fallback", model, problems, str(e),
                               total_ms, None, None, msgs, rejected)
        total_ms += out["latency_ms"]
        problems = check_explanation(out["text"], context)
        if not problems:
            return Explanation(out["text"], "llm", model, [], "", total_ms, out["prompt_tokens"],
                               out["completion_tokens"], msgs, rejected)
        rejected = out["text"]
        msgs = msgs + [{"role": "assistant", "content": out["text"]},
                       {"role": "user", "content": "Rewrite it. Problems: " + "; ".join(problems)
                        + ". Follow the rules exactly."}]
    return Explanation(fallback_explanation(context), "fallback", model, problems,
                       "guard rejected the LLM text twice", total_ms, None, None, msgs, rejected)


# ============================================================================ one full run
@dataclass
class PredictionRun:
    X: pd.DataFrame
    pred: dict
    shap: dict
    facts: list
    graph_trace: list
    context: dict
    explanation: Explanation
    actual: dict | None
    driver: str | None
    race: str | None


def run(values: dict, unknown: dict, *, driver_id=None, race_id=None, constructor_id=None,
        retriever=None, model: str | None = None, source: dict | None = None,
        mode: str = "manual") -> PredictionRun:
    """validate first (raises ValueError with the messages), then predict, explain, log."""
    errs = validate(values, unknown)
    if errs:
        raise ValueError(errs)
    from llm import DEFAULT_CHAT
    model = model or DEFAULT_CHAT[0]
    X = to_features(values, unknown)
    pred = predict(X)
    sh = explain_shap(X)
    info = race_info(race_id) if race_id is not None else None
    driver, race = driver_name(driver_id), (info["race"] if info else None)
    try:
        facts, trace = graph_facts(retriever, driver_id, race_id, constructor_id)
        actual = actual_result(retriever, driver_id, race_id)
    except Exception as e:                       # graph down: explain without facts
        facts, trace, actual = [], [{"error": f"{type(e).__name__}: {e}"}], None
    ctx = build_context(driver, race, X, pred, sh, facts)
    exp = explain_text(ctx, model)
    out = PredictionRun(X, pred, sh, facts, trace, ctx, exp, actual, driver, race)
    _log(out, values, unknown, source or {}, mode)
    return out


def _log(r: PredictionRun, values, unknown, source, mode):
    rec = {
        "time": datetime.now().isoformat(timespec="seconds"), "mode": mode,
        "driver": r.driver, "race": r.race, "form_values": values, "not_available": unknown,
        "value_source": source,
        "features": {k: (None if pd.isna(v) else float(v)) for k, v in r.X.iloc[0].items()},
        "probability": round(r.pred["probability"], 4), "threshold": round(r.pred["threshold"], 4),
        "predicted_class": "podium" if r.pred["podium"] else "no podium",
        "shap_base": round(r.shap["base"], 4),
        "shap": {k: round(float(v), 4) for k, v in r.shap["contrib"].items()},
        "graph_queries": r.graph_trace, "prompt": r.explanation.messages,
        "explanation": r.explanation.text, "explanation_source": r.explanation.source,
        "guard_problems": r.explanation.problems, "rejected_llm_text": r.explanation.rejected_text,
        "model": r.explanation.model, "error": r.explanation.error,
        "latency_ms": round(r.explanation.latency_ms, 1),
        "prompt_tokens": r.explanation.prompt_tokens,
        "completion_tokens": r.explanation.completion_tokens,
        "actual_result_shown": r.actual,
    }
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
