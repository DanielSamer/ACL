"""Step 5 - grounded answers (PDF Section 3a).

The language model ONLY turns the retrieved rows into sentences. The prompt has 3 parts:
  PERSONA - who is speaking
  CONTEXT - the user's question, the detected intent, the extracted entities, the results
            (+ what the template answers and what the figures cover)
  TASK    - use only the context, quote numbers exactly, say when the context is not enough,
            state the scope, never add a count or a name that is not in the context
Few-shot adds three worked examples (real rows from the graph, other drivers/races than the
test questions). Zero-shot is the same prompt without them.

If the call fails (no key, network, rate limit), the interface shows only "API connection error"
and the answer falls back to a direct reading of the retrieved rows (fallback_answer).
"""
import json
from dataclasses import dataclass, field

from llm import LLMError, chat

API_ERROR = "API connection error"

PERSONA = (
    "You are PitWall, the race-data analyst of a Formula 1 team. You answer fans' questions about "
    "F1 history in a friendly, conversational but precise way. You only report what the team's "
    "knowledge graph returned; you never use your own memory of Formula 1."
)

TASK = """Answer the user's question using ONLY the results above.
Rules:
1. Use only the facts in the results. Do not use your own knowledge of Formula 1.
2. Quote every number exactly as it appears in the results (you may write 0.656 as 65.6%).
3. Do not add any count, name, date or record that is not in the results.
4. If the results do not contain what the question asks, say so clearly instead of guessing.
5. Briefly state the scope of the figures (use the 'Scope' line), e.g. Grand Prix results only.
6. Answer in 1 to 3 sentences, conversational but precise. Do not mention tables, rows, Cypher or JSON."""
# Before-and-after experiment (PDF Section 6), kept as evidence in eval/results/*_v2.csv:
# v2 added a rule 7 ("worked examples only show the answer style; every name, team, year and
# number must appear in THIS question's Results block") to stop the 7B model copying names from
# the examples. It made things worse (ALLaM few-shot faithfulness 0.733 -> 0.633; the model began
# talking about the examples, e.g. "no data about Vettel in 2013"), so the deployed prompt is v1.

FEW_SHOT = [
    {
        "question": "How did Vettel do in 2013?",
        "intent": "driver_performance",
        "entities": {"driver": "Sebastian Vettel", "season": "2013"},
        "description": "A driver's entries, starts, wins, podiums, points and average finish",
        "scope": "Grand Prix results only (no sprints). Avg_Finish = average finishing order over starts.",
        "rows": [{"Driver": "Sebastian Vettel", "First_Season": 2013, "Last_Season": 2013, "Entries": 19,
                  "Starts": 19, "Wins": 13, "Podiums": 16, "Points": 397.0, "Avg_Finish": 2.63}],
        "answer": "Sebastian Vettel had a dominant 2013: he won 13 of his 19 starts, stood on the podium "
                  "16 times and scored 397 points, with an average finish of 2.63. These are Grand Prix "
                  "results only.",
    },
    {
        "question": "Who was on the podium at the 2012 Brazilian Grand Prix?",
        "intent": "race_circuit_facts",
        "entities": {"race": "2012 Brazilian Grand Prix"},
        "description": "Winner and podium of one race",
        "scope": "",
        "rows": [{"Season": 2012, "Race": "Brazilian Grand Prix", "Position": 1, "Driver": "Jenson Button",
                  "Constructor": "McLaren", "Points": 25.0},
                 {"Season": 2012, "Race": "Brazilian Grand Prix", "Position": 2, "Driver": "Fernando Alonso",
                  "Constructor": "Ferrari", "Points": 18.0},
                 {"Season": 2012, "Race": "Brazilian Grand Prix", "Position": 3, "Driver": "Felipe Massa",
                  "Constructor": "Ferrari", "Points": 15.0}],
        "answer": "Jenson Button won the 2012 Brazilian Grand Prix for McLaren, with the Ferrari pair "
                  "Fernando Alonso in second and Felipe Massa in third.",
    },
    {
        "question": "How many times did Räikkönen reach Q3 in 2003?",
        "intent": "qualifying_grid",
        "entities": {"driver": "Kimi Räikkönen", "season": "2003"},
        "description": "A driver's poles, Q3 appearances, front rows and average qualifying position",
        "scope": "Qualifying data exists only from 1994. Q3 exists only from 2006.",
        "rows": [{"Driver": "Kimi Räikkönen", "First_Season": 2003, "Last_Season": 2003, "Sessions": 16,
                  "Poles": 2, "Front_Rows": 4, "Q3_Appearances": 0, "Avg_Qualifying_Position": 6.81}],
        "answer": "Q3 did not exist yet in 2003 (it only started in 2006), so the data has no Q3 "
                  "appearances for Kimi Räikkönen that year. What it does show is that he qualified on "
                  "pole 2 times in 16 sessions, with an average qualifying position of 6.81.",
    },
]


def _context_block(question, intent, entities, description, scope, rows, previous=None) -> str:
    follow = (f"This is a follow-up to the previous question: \"{previous}\". "
              f"The entities below already combine both.\n") if previous else ""
    return (f"User question: {question}\n{follow}"
            f"Detected intent: {intent}\n"
            f"Extracted entities: {json.dumps(entities, ensure_ascii=False)}\n"
            f"What the results answer: {description}\n"
            f"Scope: {scope or 'Formula 1 World Championship data, 1950-2024.'}\n"
            f"Results ({len(rows)} rows):\n{json.dumps(rows, ensure_ascii=False, indent=1)}")


def build_messages(question, intent, entities, retrieval, few_shot: bool, previous=None) -> list:
    """Persona (system) + optional worked examples + context and task (user)."""
    msgs = [{"role": "system", "content": PERSONA}]
    if few_shot:
        for ex in FEW_SHOT:
            msgs.append({"role": "user", "content": "CONTEXT\n" + _context_block(
                ex["question"], ex["intent"], ex["entities"], ex["description"], ex["scope"],
                ex["rows"]) + "\n\nTASK\n" + TASK})
            msgs.append({"role": "assistant", "content": ex["answer"]})
    msgs.append({"role": "user", "content": "CONTEXT\n" + _context_block(
        question, intent, entities, retrieval.description, retrieval.scope, retrieval.rows, previous)
        + "\n\nTASK\n" + TASK})
    return msgs


def fallback_answer(retrieval) -> str:
    """Direct reading of the retrieved rows (used when the LLM call fails or has no key)."""
    lines = [f"From the knowledge graph ({retrieval.description}):"]
    for row in retrieval.rows[:10]:
        lines.append("• " + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in row.items()
                                       if v not in (None, [], "")))
    if len(retrieval.rows) > 10:
        lines.append(f"… and {len(retrieval.rows) - 10} more rows.")
    if retrieval.scope:
        lines.append(f"Scope: {retrieval.scope}")
    return "\n".join(lines)


@dataclass
class Answer:
    model: str
    text: str                     # what the user sees
    ok: bool                      # False -> API failed, text is the fallback reading
    error: str = ""               # shown to the user only as API_ERROR
    few_shot: bool = True
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    messages: list = field(default_factory=list)


def generate(model, question, intent, entities, retrieval, few_shot=True, previous=None) -> Answer:
    """previous = the question a follow-up refers to ('And in 2020?' -> 'Who gained most places...')."""
    msgs = build_messages(question, intent, entities, retrieval, few_shot, previous)
    try:
        out = chat(model, msgs)
        return Answer(model, out["text"], True, "", few_shot, out["latency_ms"],
                      out["prompt_tokens"], out["completion_tokens"], msgs)
    except LLMError as e:
        return Answer(model, fallback_answer(retrieval), False, str(e), few_shot, 0.0, None, None, msgs)
