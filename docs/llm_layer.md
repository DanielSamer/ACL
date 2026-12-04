# Step 5: LLM Layer (PDF Section 3)

The language model only **turns the retrieved rows into sentences**. It never writes Cypher, never
fills a gap, and is never called for refusals, clarifying questions or "no data" replies.

| File | Role |
|---|---|
| `app/llm.py` | Groq client (free tier, OpenAI-compatible HTTP API, no extra package). Key from `GROQ_API_KEY` or the git-ignored `.env` |
| `app/answer.py` | Grounded-answer prompt (persona / context / task), few-shot examples, fallback reading, `generate()` |
| `app/assistant.py` | Whole pipeline in one call (intent → entities → template → LLM answers) + turn log |
| `eval/qa_testset.csv` | 40 question-answering items (33 conversations): standard, follow-ups, ambiguous names, out-of-scope, empty results |
| `eval/eval_llm.py` | Model comparison, zero-shot vs few-shot, metrics, pipeline error stages |

## 1. Provider and models (fast, easy, free)
**Groq** free tier: no credit card, very fast inference, several model families behind one API.

| Model id | Family | Size | Role |
|---|---|---|---|
| `allam-2-7b` | SDAIA ALLaM 2 | 7B | small |
| `qwen/qwen3.8-27b` | Alibaba Qwen 3.8 | 27B | medium |
| `openai/gpt-oss-120b` | OpenAI gpt-oss | 120B (MoE) | large |
| `openai/gpt-oss-20b` | OpenAI gpt-oss | 20B | optional 4th |

These were the chat models Groq offered on 2026-12-04. The Llama 3.x models first planned were no
longer listed (`llm.available_models()` checks this).

Three families and three sizes are compared (PDF: *"at least three models … mix families and sizes"*).
Temperature 0, so runs are repeatable. The reasoning models return only the final answer (hidden reasoning).

## 2. The grounded-answer prompt (three parts, PDF 3a)
* **Persona (system):** *PitWall, the race-data analyst of a Formula 1 team … only reports what the team's
  knowledge graph returned; never uses its own memory of Formula 1.*
* **Context:** user question, detected intent, extracted entities, what the template answers, its
  **scope** line (e.g. *"Pit-stop data exists only from 2011"*), and the result rows (JSON).
* **Task:** use only the results; quote numbers exactly; no count, name, date or record that is not in
  the results; say when the results do not contain the answer; state the scope; 1–3 conversational sentences.

**Few-shot** adds three worked examples before the question. Their rows are **real graph results** for
other drivers and races than the test questions (Vettel 2013, the 2012 Brazilian GP podium, and
Räikkönen's 2003 qualifying, which also shows how to state a scope limit: Q3 did not exist in 2003).
**Zero-shot** is the identical prompt without the examples.

## 3. Failure handling
If the call fails (no key, network, HTTP error, rate limit after retries), the interface shows only
**"API connection error"**, and the answer falls back to a **direct reading of the retrieved rows**
(`answer.fallback_answer`), so the user still sees the facts. The detailed error is written to the log only.

## 4. Turn log (PDF 3b)
Every turn is appended to `logs/turns.jsonl` (git-ignored): user message, status, intent (+ reason),
entities, parameters, cache, template, Cypher, Cypher parameters, results, retrieval latency, and per
model: the full prompt, the answer, success / error, latency, prompt tokens and completion tokens.

## 5. Evaluation design (PDF 3a and 6)
* **Gold facts** = the rows of the correct template, produced at evaluation time by running each item with
  its gold intent. No hand-written numbers. Each item names the result columns its answer must contain
  (e.g. `Podiums`, or `Driver|Places_Gained`).
* **Same prompts, same retrieved context** for every model and both prompting styles.
* **Metrics**
  * **Correctness:** every key gold value appears in the answer (numbers in any exact form, e.g.
    0.656 = 65.6%; names in full or by surname).
  * **Faithfulness:** the answer contains no number and no known driver or team name that is absent
    from the context.
  * **Out-of-scope refusal:** share of out-of-scope items refused by the pipeline. It is the same for
    every model, because refusals are made by rules before any model is called.
  * **Explanation fidelity:** measured in Section 4 (prediction explanations).
  * **Mean latency, mean prompt and completion tokens.**
* **Baseline:** the fallback reading scores correctness 1.0 and faithfulness 1.0. This validates the
  metrics: gold values are found, and an exact reading is never flagged as unsupported.

## 6. Pipeline check on the 40 items (deployed classifier vs gold)
38 / 40 fully correct; out-of-scope refusal 5 / 5. Both failures are at the **intent** stage:
* "Who was on pole for the 2022 Monaco Grand Prix?" → asked to rephrase (margin rule)
* "How many races were there in 2021?" → wrong intent, then a clarifying question

## 7. Results (run v1: 30 answerable items, same prompts and same retrieved rows for every model)
Source: `eval/results/llm_summary_v1.csv`. Every answer is in `eval/results/llm_answers.csv`.

| Model | Prompt | Correctness | Faithfulness | Out-of-scope refusal | Mean latency | Prompt tokens | Completion tokens |
|---|---|---|---|---|---|---|---|
| fallback (direct reading) | – | 1.000 | 1.000 | 1.0 | 0 ms | 0 | 0 |
| ALLaM 2 (7B) | zero-shot | 0.800 | 0.800 | 1.0 | 496 ms | 599 | 92 |
| ALLaM 2 (7B) | few-shot | 0.767 | **0.733** | 1.0 | 504 ms | 2115 | 82 |
| Qwen 3.8 (27B) | zero-shot | 1.000 | 0.967 | 1.0 | 544 ms | 548 | 50 |
| Qwen 3.8 (27B) | few-shot | 1.000 | 1.000 | 1.0 | 689 ms | 1943 | 39 |
| gpt-oss (120B) | zero-shot | 1.000 | 1.000 | 1.0 | 799 ms | 541 | 91 |
| gpt-oss (120B) | few-shot | 1.000 | 1.000 | 1.0 | 624 ms | 1764 | 66 |

All 180 calls succeeded (no API errors).

**Findings**
* **Size matters most.** The 7B model is the only one that invents facts. Examples: "Ricciardo from
  **Red Bull**" (the rows say nothing of his team), "In **2006** he achieved 91 wins" (91 is his career
  total), "concluded on November **28th**" (no date in the results), and wrong "most places gained"
  drivers. Qwen 27B and gpt-oss 120B are exact.
* **Zero-shot vs few-shot.** Few-shot **helps** Qwen (faithfulness 0.967 → 1.000: zero-shot added
  "Mercedes teammates", which is not in the rows) and makes no difference for gpt-oss. It **hurts** ALLaM
  (0.800 → 0.733): the small model copies names from the worked examples into unrelated answers
  ("Sebastian Vettel competed in all of them", "Sebastian Vettel's drivers"). Few-shot also costs about
  3.5× more prompt tokens (≈ 1,800–2,100 vs ≈ 540–590).
* **Latency** is about 0.5–0.8 s per answer for every model on Groq's free tier.
* **Out-of-scope refusal** is 1.0 for every model, because refusals are decided by rules before any model is
  called (the LLM is never asked to refuse).
* **Weakest metric in this first run: ALLaM few-shot faithfulness (0.733).** It is the target of the
  before-and-after improvement (PDF Section 6).

**Metric fixes made before recording v1** (measurement bugs, not model errors; the same cached answers
were re-scored, with no new API calls): the default scope line "1950-2024" is part of the context; numbers
with thin-space or comma thousands ("1 566"); "83.1 %" with a space; number words ("twice" = 2).

**Deployed default for the chat:** gpt-oss-120b and Qwen 3.8 27B, both with few-shot (best correctness
and faithfulness). The user can pick any two of the compared models.

## 8. Issue found with the real models: follow-ups (fixed)
**Problem.** "And in 2020?" right after "Which driver gained the most places from the grid at Monza in
2021?" was answered wrongly:
1. The template router only saw "And in 2020?", which has no grid wording, so it chose the
   qualifying-order template instead of `grid_gains`.
2. The LLM saw only "And in 2020?". Both models then took "Räikkönen / Q3" from a **few-shot example**
   and answered about him.

**Fix.** A follow-up, or an answer to a clarifying question ("Michael"), is routed and answered together
with the question it continues (`assistant.py`: `anchor` / `asked`). The prompt adds
*This is a follow-up to the previous question: "…"*. The evaluation does the same, so comparisons stay fair.

**After.** "And in 2020?" → `grid_gains` for the 2020 Italian GP (Gasly and Latifi, +9 places each).
"Michael" → Michael Schumacher's career stats.

**Known limitation (Step 3, not the LLM).** A first name alone ("What about Ralf?") is not recognised,
since the PDF requires full names or surnames, so the cached driver is kept. Both models then said they
had no figures for Ralf, instead of presenting Michael's numbers as his. The grounding rules work.
