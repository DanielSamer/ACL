"""Step 6 - the prediction view (PDF Section 4 + Section 5 'prediction view').

Two ways in:
  * from the chat: open_from_chat(params) fills the form from the extracted entities
    (driver, race, grid, qualifying) and the Milestone 1 feature row; values the user did not
    give are shown in GRAY until edited.
  * manual: every field starts empty; missing or out-of-range values are refused with a message
    and no probability is shown.

render() draws the view; the Streamlit app (streamlit_app.py) calls it.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
import streamlit as st                 # noqa: E402

import predictor as P                  # noqa: E402

GRAY_CSS = """
<style>
div[class*="st-key-gray_"] input { color: #9aa0a6 !important; }
div[class*="st-key-gray_"] label p { color: #9aa0a6 !important; }
</style>
"""


# ------------------------------------------------------------------ state helpers
def _load_form(state: P.FormState, mode: str):
    ss = st.session_state
    for f in P.FIELDS:
        ss[f"in_{f.name}"] = state.values[f.name]
        ss[f"na_{f.name}"] = state.unknown[f.name]
    ss["pred_prefill"] = {"values": dict(state.values), "unknown": dict(state.unknown),
                          "source": dict(state.source)}
    ss["pred_ids"] = {"driver_id": state.driver_id, "race_id": state.race_id,
                      "constructor_id": state.constructor_id}
    ss["pred_notes"] = list(state.notes)
    ss["pred_mode"] = mode
    ss.pop("pred_result", None)
    ss.pop("pred_errors", None)


def open_from_chat(params: dict):
    """Called by the chat when the intent is podium_prediction (params from session.py)."""
    state = P.prefill(params.get("driverId"), params.get("raceId"),
                      params.get("grid"), params.get("qualiPos"))
    _load_form(state, "chat")


def _gray(name: str) -> bool:
    """Gray = value not given by the user (from data or a default) and not edited since."""
    pre = st.session_state.get("pred_prefill")
    if not pre or pre["source"].get(name) in ("message", "user"):
        return False
    same_value = st.session_state.get(f"in_{name}") == pre["values"].get(name)
    same_na = st.session_state.get(f"na_{name}", False) == pre["unknown"].get(name, False)
    return same_value and same_na


# ------------------------------------------------------------------ the form
def _field(f: P.Field):
    rg = P.ranges().get(f.name)
    unit = f" ({f.unit})" if f.unit else ""
    limits = f"  \nValid range: {P._fmt(rg[0])}–{P._fmt(rg[1])}{'%' if f.kind == 'pct' else ''} " \
             f"(seen in the 1950–2024 data)." if rg else ""
    help_ = f.help + limits + (f"  \nTick 'not available' when {f.unknown}." if f.unknown else "")
    key = f"{'gray' if _gray(f.name) else 'ok'}_{f.name}"
    with st.container(key=key):
        if f.kind == "bool":
            if f.unknown:
                c1, c2 = st.columns([3, 2])
                with c1:
                    st.checkbox(f.label, key=f"in_{f.name}", help=help_,
                                disabled=st.session_state.get(f"na_{f.name}", False))
                with c2:
                    st.checkbox("not available", key=f"na_{f.name}")
            else:
                st.checkbox(f.label, key=f"in_{f.name}", help=help_)
            return
        disabled = (f.name == "grid" and st.session_state.get("in_pit_lane")) or \
                   (f.name == "q1_gap_pct" and st.session_state.get("na_quali_pos"))
        step = 1 if f.kind == "int" else (0.5 if f.kind == "pct" else 0.01)
        fmt = "%d" if f.kind == "int" else "%.2f"
        if f.unknown:
            c1, c2 = st.columns([3, 2])
            with c1:
                st.number_input(f.label + unit, key=f"in_{f.name}", step=step, format=fmt,
                                help=help_, placeholder="enter a value",
                                disabled=disabled or st.session_state.get(f"na_{f.name}", False))
            with c2:
                st.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
                st.checkbox("not available", key=f"na_{f.name}", disabled=disabled)
        else:
            st.number_input(f.label + unit, key=f"in_{f.name}", step=step, format=fmt,
                            help=help_, placeholder="enter a value", disabled=disabled)


def _race_picker():
    """Optional: choose a real driver and race to fill the form from the Milestone 1 table."""
    t = P.feature_table()
    with st.expander("Fill from a real driver and race (optional)", expanded=False):
        years = sorted(t.year.unique(), reverse=True)
        c1, c2, c3 = st.columns([1, 3, 3])
        year = c1.selectbox("Season", years, key="pick_year")
        races = t[t.year == year].drop_duplicates("raceId").sort_values("round")
        race_opts = {int(r.raceId): f"R{int(r['round'])} {r.race_name}" for _, r in races.iterrows()}
        rid = c2.selectbox("Race", list(race_opts), format_func=race_opts.get, key="pick_race")
        entrants = t[t.raceId == rid].sort_values("grid_eff")
        drv_opts = {int(d): (P.driver_name(int(d)) or f"driver {int(d)}") for d in entrants.driverId}
        did = c3.selectbox("Driver", list(drv_opts), format_func=drv_opts.get, key="pick_driver")
        if st.button("Fill the form", key="pick_fill"):
            _load_form(P.prefill(did, rid), "manual (filled from data)")
            st.rerun()


# ------------------------------------------------------------------ results
def _shap_plot(r: P.PredictionRun, top=10):
    c = r.shap["contrib"]
    idx = c.abs().sort_values(ascending=False).index[:top][::-1]
    labels = [f"{P.FEATURE_NAMES[f]} = {P.feature_value_text(f, float(r.X[f].iloc[0]))}" for f in idx]
    vals = [c[f] * 100 for f in idx]
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(idx) + 1.2))
    ax.barh(labels, vals, color=["#2a9d8f" if v > 0 else "#e76f51" for v in vals])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("contribution to the podium probability (percentage points)")
    ax.set_title(f"Local SHAP: {r.shap['base'] * 100:.1f}% (average) → "
                 f"{r.pred['probability'] * 100:.1f}% (this row)", fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def _show_result(r: P.PredictionRun):
    p = r.pred
    st.subheader(f"{r.driver or 'Driver'} — {r.race or 'manual input'}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Podium probability", f"{p['probability'] * 100:.1f}%")
    c2.metric("Prediction", "Podium" if p["podium"] else "No podium",
              help=f"Podium when the probability is at least {p['threshold'] * 100:.1f}% "
                   "(the F1-best threshold chosen on the Milestone 1 validation set).")
    if r.actual:
        pos = r.actual.get("Position")
        fin = f"P{pos}" if pos else (r.actual.get("Status") or "not classified")
        c3.metric("Actual finish", fin,
                  help="Shown for comparison only. The model and the explanation never see it.")
    else:
        c3.metric("Actual finish", "unknown",
                  help="No result in the knowledge graph (manual input, future race, or the "
                       "graph is not reachable).")

    left, right = st.columns([1, 1])
    with left:
        st.pyplot(_shap_plot(r), clear_figure=True)
        st.caption("Green bars pushed the model's estimate up, red bars pulled it down. "
                   "This shows what the model relies on, not what causes a podium.")
    with right:
        e = r.explanation
        st.markdown("**Explanation**")
        st.write(e.text)
        if e.source == "llm":
            st.caption(f"Model: {e.model} · {e.latency_ms:.0f} ms · "
                       f"{e.prompt_tokens} in / {e.completion_tokens} out tokens")
        elif e.error and "guard" not in e.error:
            st.caption("API connection error — explanation written from the SHAP values directly.")
        else:
            st.caption("The language-model text was rejected by the guard "
                       f"({'; '.join(e.problems)}); explanation written from the SHAP values directly.")

    with st.expander("Details: prompt context, knowledge-graph facts, guard"):
        st.markdown("**Pre-race knowledge-graph facts** (races strictly before this race)")
        if r.facts:
            for f in r.facts:
                st.caption(f["description"])
                st.dataframe(f["rows"], use_container_width=True)
        elif any("error" in t for t in r.graph_trace):
            st.caption("Knowledge graph not reachable: explained without graph facts.")
        else:
            st.caption("No graph facts (no driver/race selected, or no earlier data).")
        for t in r.graph_trace:
            if "cypher" in t:
                st.code(t["cypher"], language="cypher")
                st.caption(f"params: {t['params']}")
        st.markdown("**Context sent to the language model**")
        st.json(r.context, expanded=False)
        if r.explanation.rejected_text:
            st.markdown("**Rejected language-model text**")
            st.write(r.explanation.rejected_text)
        st.caption(f"SHAP additivity check: |base + sum − p| = {r.shap['additivity_gap']:.2e}")


# ------------------------------------------------------------------ the view
def render(retriever=None, model: str | None = None):
    ss = st.session_state
    st.markdown(GRAY_CSS, unsafe_allow_html=True)
    st.header("Podium prediction")
    if "pred_prefill" not in ss:
        _load_form(P.empty_form(), "manual")

    top = st.columns([3, 1])
    mode = ss.get("pred_mode", "manual")
    top[0].caption(
        "Filled from your chat message. Gray values were not in your message: they come from the "
        "Milestone 1 data (earlier races only) or are defaults. Edit anything, then press Predict."
        if mode == "chat" else
        "Enter the pre-race values. Every field is required (or tick 'not available' where offered).")
    if top[1].button("Clear form"):
        _load_form(P.empty_form(), "manual")
        st.rerun()
    for n in ss.get("pred_notes", []):
        st.info(n)
    _race_picker()

    ids = ss.get("pred_ids", {})
    if ids.get("driver_id") is not None and ids.get("race_id") is not None:
        info = P.race_info(ids["race_id"])
        st.markdown(f"**Driver:** {P.driver_name(ids['driver_id'])} · "
                    f"**Race:** {info['race'] if info else ids['race_id']}"
                    + (f" ({info['date']})" if info else ""))

    groups = {}
    for f in P.FIELDS:
        groups.setdefault(f.group, []).append(f)
    cols = st.columns(2)
    for i, g in enumerate(P.GROUP_ORDER):
        with cols[i % 2]:
            st.markdown(f"**{g}**")
            for f in groups[g]:
                _field(f)

    if st.button("Predict", type="primary"):
        values = {f.name: ss.get(f"in_{f.name}") for f in P.FIELDS}
        unknown = {f.name: bool(ss.get(f"na_{f.name}", False)) for f in P.FIELDS}
        errs = P.validate(values, unknown)
        if errs:
            ss["pred_errors"] = errs
            ss.pop("pred_result", None)
        else:
            ss.pop("pred_errors", None)
            pre = ss["pred_prefill"]
            source = {f.name: (pre["source"][f.name] if _gray(f.name) or pre["source"][f.name] == "message"
                               else "user") for f in P.FIELDS}
            with st.spinner("Scoring, computing SHAP and writing the explanation ..."):
                ss["pred_result"] = P.run(values, unknown, driver_id=ids.get("driver_id"),
                                          race_id=ids.get("race_id"),
                                          constructor_id=ids.get("constructor_id"),
                                          retriever=retriever, model=model, source=source,
                                          mode=mode)
    if ss.get("pred_errors"):
        st.error("No prediction: please fix these values.\n\n" +
                 "\n".join(f"- {e}" for e in ss["pred_errors"]))
    if ss.get("pred_result"):
        _show_result(ss["pred_result"])
