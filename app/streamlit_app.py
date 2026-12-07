"""F1 Graph-RAG assistant - Streamlit app (PDF Section 5): two views, Chat and Prediction.

Run from the project root:
    .venv/Scripts/streamlit run app/streamlit_app.py

Chat view        -> chat_view.py        (history, two models side by side, retrieval trace, cache)
Prediction view  -> prediction_view.py  (form, probability, class, actual finish, SHAP + explanation)
A prediction question in the chat ('Predict Norris at the 2024 Miami Grand Prix') switches to the
prediction view with the extracted values filled in.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st                              # noqa: E402

import chat_view                                    # noqa: E402
import prediction_view                              # noqa: E402
from llm import COMPARED, DEFAULT_CHAT, MODELS, api_key   # noqa: E402

st.set_page_config(page_title="F1 PitWall assistant", layout="wide")


@st.cache_resource(show_spinner="Loading the intent classifier and the names (first time only) ...")
def _resources():
    from gazetteer import Gazetteer
    from intent_classifier import load_classifier
    from retrieval import Retriever
    return Gazetteer.load(), load_classifier(), Retriever()


def _assistant():
    from assistant import Assistant
    from session import Session
    g, clf, retriever = _resources()
    if "assistant" not in st.session_state:
        st.session_state.assistant = Assistant(Session(g, classifier=clf), retriever)
    return st.session_state.assistant


def _open_prediction(params):
    prediction_view.open_from_chat(params)
    st.session_state["goto"] = "Prediction"


# ------------------------------------------------------------------ sidebar
ss = st.session_state
if "goto" in ss:                                   # switch view (must happen before the radio)
    ss["view"] = ss.pop("goto")
choices = [m for m in MODELS if m in COMPARED] + [m for m in MODELS if m not in COMPARED]
with st.sidebar:
    st.title("🏁 PitWall")
    st.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)
    st.markdown("**Language models**")
    model_a = st.selectbox("Model A", choices, index=choices.index(DEFAULT_CHAT[0]), key="model_a")
    model_b = st.selectbox("Model B", [m for m in choices if m != model_a],
                           index=0 if DEFAULT_CHAT[1] == model_a else
                           [m for m in choices if m != model_a].index(DEFAULT_CHAT[1]), key="model_b")
    st.caption("The chat shows both answers side by side. The prediction explanation uses Model A.")
    if not api_key():
        st.warning("No GROQ_API_KEY: answers are written directly from the retrieved results.")
    st.divider()
    st.markdown("**Entity cache**")
    cache = ss.assistant.session.cache_view() if "assistant" in ss else {}
    if cache:
        st.dataframe([{"slot": k, "value": v} for k, v in cache.items()], hide_index=True,
                     width="stretch")
    else:
        st.caption("Empty — it fills as you ask questions.")
    if st.button("New conversation"):
        for k in ("assistant", "turns"):
            ss.pop(k, None)
        st.rerun()

# ------------------------------------------------------------------ views
if ss["view"] == "Chat":
    chat_view.render(_assistant(), (model_a, model_b), _open_prediction)
else:
    try:
        retriever = _resources()[2]
    except Exception:
        retriever = None
    prediction_view.render(retriever=retriever, model=model_a)
