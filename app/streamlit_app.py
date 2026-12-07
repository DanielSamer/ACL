"""F1 Graph-RAG assistant - Streamlit app (two views: Chat, Prediction).

Run from the project root:
    .venv/Scripts/streamlit run app/streamlit_app.py

Step 6 status: the Prediction view is complete. The Chat view here is the basic version
(conversation + routing to the prediction view); Section 5 extends it with the retrieval trace,
the cache panel and the side-by-side model comparison.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st                              # noqa: E402

import prediction_view                              # noqa: E402
from llm import DEFAULT_CHAT, MODELS, api_key       # noqa: E402

st.set_page_config(page_title="F1 PitWall assistant", layout="wide")


@st.cache_resource(show_spinner="Loading the classifier and the names ...")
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


# ------------------------------------------------------------------ sidebar
ss = st.session_state
if "goto" in ss:                                   # switch view (set before the radio exists)
    ss["view"] = ss.pop("goto")
with st.sidebar:
    st.title("PitWall")
    st.radio("View", ["Chat", "Prediction"], key="view")
    model = st.selectbox("Explanation / answer model", list(MODELS), format_func=lambda m: m,
                         index=list(MODELS).index(DEFAULT_CHAT[0]), key="model")
    if not api_key():
        st.caption("No GROQ_API_KEY: answers and explanations are written from the data directly.")


# ------------------------------------------------------------------ chat (basic)
def chat_view():
    st.header("Chat")
    hist = ss.setdefault("history", [])
    for role, text in hist:
        with st.chat_message(role):
            st.write(text)
    msg = st.chat_input("Ask about F1, or e.g. 'Predict Norris at the 2024 Miami Grand Prix'")
    if not msg:
        return
    hist.append(("user", msg))
    with st.spinner("Thinking ..."):
        r = _assistant().ask(msg, models=[model])
    hist.append(("assistant", r.message))
    if r.status == "prediction":                   # PDF 4a: open the prediction view, pre-filled
        prediction_view.open_from_chat(r.params)
        ss["goto"] = "Prediction"
    st.rerun()


if ss["view"] == "Chat":
    chat_view()
else:
    try:
        retriever = _resources()[2]
    except Exception:
        retriever = None
    prediction_view.render(retriever=retriever, model=model)
