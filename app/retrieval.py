"""Step 4 - graph retrieval: pick the template, pass the entities as parameters, run it.

    Turn (from session.py: intent + params)  ->  select_template()  ->  Graph.run(cypher, params)
                                              ->  RetrievalResult (rows, or "no data")

* The LLM never writes Cypher. The template is chosen by rules from the intent, the entities
  that are present, and a few wording cues ('slowest' -> slowest stops, 'lost' -> grid losses).
* Entities are passed ONLY as query parameters (never pasted into the Cypher text).
* No rows -> NO_DATA_MESSAGE. The LLM is not asked to fill the gap (PDF 2b).
"""
import re
from dataclasses import dataclass, field

from intent_common import normalize
from templates import TEMPLATES

NO_DATA_MESSAGE = "The knowledge graph has no data for that question."
ALL_PARAMS = ("driverId", "driver2Id", "constructorId", "circuitId", "raceId",
              "yearFrom", "yearTo", "beforeDate")


@dataclass
class RetrievalResult:
    template_id: str
    description: str
    cypher: str
    params: dict
    rows: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    empty: bool = False
    message: str = ""             # NO_DATA_MESSAGE when empty
    scope: str = ""               # what the figures cover (for the LLM prompt)
    hops: str = ""
    graphical: bool = False
    latency_ms: float = 0.0


def _has(text, pattern):
    return re.search(pattern, text) is not None


def select_template(intent: str, p: dict, message: str = "") -> str | None:
    """Choose the template for an intent from the entities present and the wording."""
    t = normalize(message)
    race, driver, circuit = p.get("raceId"), p.get("driverId"), p.get("circuitId")

    if intent == "driver_performance":
        return "driver_at_circuit" if circuit else "driver_stats"

    if intent == "constructor_performance":
        return "constructor_at_circuit" if circuit else "constructor_stats"

    if intent == "head_to_head":
        return "h2h_qualifying" if _has(t, r"qualif|\bquali\b|\bpoles?\b|out-?qualif") else "h2h_finishes"

    if intent == "race_circuit_facts":
        if race and driver:
            return "driver_race_result"
        if race:
            return "race_podium"
        return "circuit_info" if circuit else None

    if intent == "qualifying_grid":
        if race:
            if _has(t, r"\b(lost|lose|loses|dropped|drop|fell|worst)\b"):
                return "grid_losses"
            if _has(t, r"\b(gain|gained|gains|climb|climbed|made up|improv|places|positions)"):
                return "grid_gains"
            return "race_qualifying"
        return "driver_qualifying" if driver else None

    if intent == "pit_stops":
        if race:
            if _has(t, r"\b(slowest|longest)\b"):
                return "race_slowest_stops"
            if _has(t, r"\b(fastest|quickest|shortest)\b") and not driver:
                return "race_fastest_stops"
            return "race_stops_per_driver"
        return "driver_avg_stops" if driver else None

    if intent == "season_history":
        if _has(t, r"\b(changed|switched|moved|joined|left)\b|\bteam changes?\b|\bnew teams?\b"):
            return "team_changes"
        if _has(t, r"\bhow many drivers\b|\b(which|what|list|name|all|every)( the)? drivers?\b|"
                   r"\bdrivers? (raced|competed|took part|entered)\b"):
            return "season_drivers"
        if _has(t, r"\bcalendar\b|\bschedule\b|\brounds?\b|\b(first|last|opening|final)\b|\bopened\b|"
                   r"\bhow many (races|grands prix)\b"):
            return "season_calendar"
        return "season_leaders"

    if intent == "fastest_laps":
        if race:
            return "race_fastest_lap"
        if driver:
            return "driver_fastest_laps"
        if circuit:
            if _has(t, r"\bmost\b|\bhow many\b|\bleads?\b|\bleader|\bcount\b"):
                return "circuit_fastest_lap_leaders"
            return "circuit_lap_record"
        return None

    return None          # podium_prediction / out_of_scope: no question-answering template


def prepare_params(template_id: str, p: dict) -> dict:
    """Every parameter the Cypher mentions is passed (None if absent). A season becomes a
    one-year range. Team changes with one season compare it with the season before."""
    out = {k: p.get(k) for k in ALL_PARAMS}
    if p.get("season") is not None:
        out["yearFrom"] = out["yearTo"] = p["season"]
    if template_id == "team_changes" and p.get("season") is not None:
        out["yearFrom"], out["yearTo"] = p["season"] - 1, p["season"]
    if template_id == "season_calendar" and out["yearFrom"] is None:
        out["yearFrom"] = out["yearTo"]
    used = TEMPLATES[template_id].params
    return {k: v for k, v in out.items() if k in used}


def _empty(rows: list) -> bool:
    """No rows, or one row with nothing in it (e.g. a count of 0 and an empty list)."""
    if not rows:
        return True
    return all(all(v in (None, 0, 0.0, [], "") for v in r.values()) for r in rows)


class Retriever:
    def __init__(self, graph=None):
        if graph is None:
            from graph import Graph
            graph = Graph()
        self.graph = graph

    def run_template(self, template_id: str, params: dict) -> RetrievalResult:
        t = TEMPLATES[template_id]
        missing = [k for k in t.params if k not in params]
        if missing:
            raise ValueError(f"{template_id}: missing parameters {missing}")
        rows, cols, ms = self.graph.run(t.cypher, {k: params[k] for k in t.params})
        empty = _empty(rows)
        return RetrievalResult(t.id, t.description, t.cypher.strip(), {k: params[k] for k in t.params},
                               [] if empty else rows, cols, empty, NO_DATA_MESSAGE if empty else "",
                               t.scope, t.hops, t.graphical, ms)

    def retrieve(self, intent: str, params: dict, message: str = "") -> RetrievalResult | None:
        """Question answering: intent + entities (+ wording) -> template -> rows."""
        tid = select_template(intent, params, message)
        if tid is None:
            return None
        return self.run_template(tid, prepare_params(tid, params))
