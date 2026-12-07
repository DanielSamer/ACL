"""Step 7 - the chat view (PDF Section 5).

  1. conversation history, clarifying questions included, in one thread
  2. two chosen language models answer side by side, each labelled with its model id;
     a failed call shows only "API connection error" and the direct reading of the results
  3. retrieval trace for in-domain answers: intent + entities, Cypher + parameters, raw results,
     and for graphical results the subgraph (drawing, node table, edge table, statements);
     non-graphical results (a maximum, an average) are shown as plain values
  4. out-of-domain refusals have no trace
  5. the entity cache is visible (sidebar, and the snapshot of each turn in its trace)
"""
import pandas as pd
import streamlit as st

import graph_view
from answer import API_ERROR

TRACED = ("answer", "no_data")          # in-domain turns that ran (or tried) a template


def _answers(r):
    cols = st.columns(len(r.answers))
    for col, a in zip(cols, r.answers):
        with col:
            with st.container(border=True):
                st.markdown(f"**`{a.model}`**")
                st.write(a.text)
                if a.ok:
                    st.caption(f"{a.latency_ms:.0f} ms · {a.prompt_tokens} in / "
                               f"{a.completion_tokens} out tokens")
                else:
                    st.caption(f":red[{API_ERROR}] — showing the retrieved results directly.")


def _value_view(ret):
    """Non-graphical result: just the value(s)."""
    if len(ret.rows) == 1:
        row = ret.rows[0]
        cols = st.columns(min(len(row), 4))
        for i, (k, v) in enumerate(row.items()):
            cols[i % len(cols)].metric(k.replace("_", " "), "—" if v in (None, "", []) else
                                       (", ".join(map(str, v)) if isinstance(v, list) else str(v)))
    else:
        st.dataframe(pd.DataFrame(ret.rows), width="stretch", hide_index=True)


def _subgraph_view(ret):
    g = graph_view.build(ret.template_id, ret.rows)
    if g is None:
        st.caption("No subgraph for this template.")
        return
    patterns, inst = graph_view.statements(g)
    st.caption(f"Subgraph behind the results: {len(g.nodes)} nodes, {len(g.edges)} edges.")
    t1, t2, t3, t4 = st.tabs(["Drawing", "Nodes", "Edges", "Statements"])
    with t1:
        st.graphviz_chart(graph_view.to_dot(g), width="stretch")
    with t2:
        st.dataframe(pd.DataFrame([{"id": n["id"], "label": n["label"], "name": n["name"],
                                    "properties": ", ".join(f"{k}={v}" for k, v in n["properties"].items())}
                                   for n in g.nodes]), width="stretch", hide_index=True)
    with t3:
        names = {n["id"]: f"{n['label']}: {n['name']}" for n in g.nodes}
        st.dataframe(pd.DataFrame([{"source": names[e["source"]], "relationship": e["relationship"],
                                    "target": names[e["target"]]} for e in g.edges]),
                     width="stretch", hide_index=True)
    with t4:
        st.markdown("**Relationship patterns**")
        st.code("\n".join(patterns), language="cypher")
        st.markdown("**Statements**")
        st.code("\n".join(inst), language="cypher")


def _trace(r):
    ret = r.retrieval
    with st.expander("Retrieval trace", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Intent:** `{r.intent}`")
            st.caption(r.intent_reason)
        with c2:
            st.markdown("**Entity cache after this turn**")
            st.json(r.cache or {}, expanded=False)
        if r.entities:
            st.markdown("**Entities**")
            st.dataframe(pd.DataFrame([{"slot": k, "value": v["label"], "id": v["value"],
                                        "source": v["source"]} for k, v in r.entities.items()]),
                         width="stretch", hide_index=True)
        for n in r.notes:
            st.caption(f"Note: {n}")
        if ret is None:
            st.info("No template matches this combination of intent and entities.")
            return
        st.markdown(f"**Template:** `{ret.template_id}` — {ret.description}")
        st.caption(f"Path: {ret.hops} · {ret.latency_ms:.0f} ms")
        st.markdown("**Cypher**")
        st.code(ret.cypher, language="cypher")
        st.markdown("**Parameters**")
        st.json(ret.params)
        st.markdown("**Raw results**")
        if ret.empty:
            st.caption("No rows: the knowledge graph has no data for that question.")
            return
        st.dataframe(pd.DataFrame(ret.rows), width="stretch", hide_index=True)
        st.markdown("**Graph view**" if ret.graphical else "**Value**")
        if ret.graphical:
            _subgraph_view(ret)
        else:
            _value_view(ret)


def _assistant_turn(r):
    if r.status == "answer" and r.answers:
        _answers(r)
    else:
        st.write(r.message)
    if r.status in TRACED:
        _trace(r)
    elif r.status == "prediction":
        ents = ", ".join(v["label"] for v in r.entities.values())
        if ents:
            st.caption(f"Extracted: {ents}")


def render(assistant, models, on_prediction):
    st.header("Chat")
    turns = st.session_state.setdefault("turns", [])
    if not turns:
        st.caption("Ask about drivers, teams, races, qualifying, pit stops or seasons, e.g. "
                   "'How many podiums did Leclerc get in 2022?'. Ask 'Predict Norris at the 2024 "
                   "Miami Grand Prix' to open the prediction view.")
    for role, item in turns:
        with st.chat_message(role):
            if role == "user":
                st.write(item)
            else:
                _assistant_turn(item)
    msg = st.chat_input("Ask a question about Formula 1")
    if not msg:
        return
    turns.append(("user", msg))
    with st.spinner("Classifying, retrieving and asking both models ..."):
        r = assistant.ask(msg, models=list(models))
    turns.append(("assistant", r))
    if r.status == "prediction":
        on_prediction(r.params)
    st.rerun()
