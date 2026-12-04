"""The question-answering pipeline in one call (used by the UI and the evaluation).

    message -> intent (Step 2) -> entities + cache (Step 3) -> template + Neo4j (Step 4)
            -> LLM answers, one per chosen model (Step 5) -> log

Only a 'ready' turn with rows reaches the LLM. Refusals, rephrase requests, clarifying questions
and "no data" replies are returned directly (the LLM never fills a gap, PDF 2b).
Every turn is appended to logs/turns.jsonl (PDF 3b): message, intent, entities, template,
Cypher, parameters, results, prompt, answer, model, latency, token counts.
"""
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime

from answer import API_ERROR, Answer, generate
from llm import DEFAULT_CHAT
from retrieval import NO_DATA_MESSAGE, Retriever

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "..", "logs", "turns.jsonl")


@dataclass
class Reply:
    question: str                            # the user's message
    message: str                             # what the assistant replies (first model's answer)
    status: str                              # answer | out_of_scope | rephrase | clarify | no_data | prediction
    intent: str | None = None
    intent_reason: str = ""
    entities: dict = field(default_factory=dict)
    retrieval: object = None                 # RetrievalResult (template, cypher, params, rows)
    answers: list = field(default_factory=list)   # one Answer per model
    cache: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    params: dict = field(default_factory=dict)


class Assistant:
    def __init__(self, session, retriever: Retriever | None = None, log_path: str | None = LOG_PATH):
        self.session = session
        self.retriever = retriever or Retriever()
        self.log_path = log_path
        self.anchor = None          # last full (non-follow-up) question that was answered
        self.asked = None           # the question that triggered the open clarifying question

    def ask(self, message: str, models=None, few_shot: bool = True) -> Reply:
        models = models or DEFAULT_CHAT
        t = self.session.process(message)
        r = Reply(message, message, t.status, t.intent, t.intent_reason, t.entities, cache=t.cache,
                  notes=t.notes, params=t.params)
        if t.status != "ready":                       # refusal / rephrase / clarifying question
            if t.status == "clarify" and t.intent_status != "clarified":
                self.asked = message                  # 'How many wins did Schumacher get?'
            r.message = t.message
            return self._log(r)
        # Which earlier question does this message continue?
        #   answer to a clarifying question ('Michael') -> the question that was clarified
        #   follow-up ('And in 2020?')                  -> the last full question answered
        if t.intent_status == "clarified" and self.asked:
            previous, self.anchor = self.asked, self.asked
        elif t.intent_status == "followup" and self.anchor:
            previous = self.anchor
        else:
            previous, self.anchor = None, message
        self.asked = None
        if t.intent == "podium_prediction":           # handled by the prediction view (Section 4)
            r.status = "prediction"
            r.message = "Opening the prediction view with these details filled in."
            return self._log(r)
        # a follow-up is routed with the wording of the question it continues
        route_text = f"{previous} {message}" if previous else message
        ret = self.retriever.retrieve(t.intent, t.params, route_text)
        r.retrieval = ret
        if ret is None or ret.empty:
            r.status, r.message = "no_data", NO_DATA_MESSAGE
            return self._log(r)
        entities = {k: v["label"] for k, v in t.entities.items()}
        r.answers = [generate(m, message, t.intent, entities, ret, few_shot, previous) for m in models]
        r.status = "answer"
        r.message = r.answers[0].text
        return self._log(r)

    # ------------------------------------------------------------------ logging
    def _log(self, r: Reply) -> Reply:
        if not self.log_path:
            return r
        ret = r.retrieval
        rec = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "user_message": r.question,
            "status": r.status,
            "reply": r.message,
            "intent": r.intent, "intent_reason": r.intent_reason,
            "entities": {k: v["label"] for k, v in r.entities.items()},
            "params": r.params, "cache": r.cache, "notes": r.notes,
            "template": ret.template_id if ret else None,
            "cypher": ret.cypher if ret else None,
            "cypher_params": ret.params if ret else None,
            "results": ret.rows if ret else None,
            "retrieval_ms": round(ret.latency_ms, 1) if ret else None,
            "answers": [{"model": a.model, "few_shot": a.few_shot, "ok": a.ok,
                         "shown": a.text if a.ok else f"{API_ERROR} -> fallback reading",
                         "error": a.error, "latency_ms": round(a.latency_ms, 1),
                         "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens,
                         "prompt": a.messages} for a in r.answers],
        }
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return r
