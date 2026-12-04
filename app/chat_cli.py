"""Try the assistant in the terminal (until the Streamlit UI exists).

Run from the project root:
    .venv/Scripts/python app/chat_cli.py

Commands:  /trace   show or hide the retrieval trace (intent, entities, template, rows)
           /cache   show the entity cache
           /reset   start a new conversation
           /quit    exit
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from answer import API_ERROR                     # noqa: E402
from assistant import Assistant                  # noqa: E402
from gazetteer import Gazetteer                  # noqa: E402
from intent_classifier import load_classifier    # noqa: E402
from llm import DEFAULT_CHAT, api_key            # noqa: E402
from session import Session                      # noqa: E402


def main():
    print("Loading the classifier, the names and the Neo4j connection ...")
    g = Gazetteer.load()
    clf = load_classifier()
    new_assistant = lambda: Assistant(Session(g, classifier=clf))   # noqa: E731
    a = new_assistant()
    trace = True
    print(f"\nF1 assistant ready. Models: {', '.join(DEFAULT_CHAT)}"
          f"{'' if api_key() else '  (no GROQ_API_KEY: answers = direct reading)'}")
    print("Ask a question, e.g. 'How many podiums did Leclerc get in 2022?'  (/quit to exit)\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/quit":
            break
        if q == "/trace":
            trace = not trace
            print(f"  (trace {'on' if trace else 'off'})\n")
            continue
        if q == "/cache":
            print(f"  cache: {a.session.cache_view()}\n")
            continue
        if q == "/reset":
            a = new_assistant()
            print("  (new conversation)\n")
            continue

        r = a.ask(q)
        if trace:
            ents = {k: f'{v["label"]} [{v["source"]}]' for k, v in r.entities.items()}
            print(f"  intent   : {r.intent}  ({r.intent_reason})")
            if ents:
                print(f"  entities : {ents}")
            if r.retrieval:
                print(f"  template : {r.retrieval.template_id}  params={r.retrieval.params}")
                print(f"  rows     : {len(r.retrieval.rows)}"
                      + (f"  first: {r.retrieval.rows[0]}" if r.retrieval.rows else ""))
            for n in r.notes:
                print(f"  note     : {n}")
        if r.answers:
            for ans in r.answers:
                head = ans.model if ans.ok else f"{ans.model}  ({API_ERROR})"
                print(f"\n  [{head}]\n  {ans.text}")
        else:
            print(f"\n  Assistant: {r.message}")
        if trace:
            print(f"\n  cache    : {r.cache}")
        print()


if __name__ == "__main__":
    main()
