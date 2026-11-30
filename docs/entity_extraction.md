# Step 3: Entity Extraction and the Session Cache (Section 1.b)

## Pipeline for one message
```
message ──► [pending clarification?] ──► intent classifier ──► entity extraction ──► resolution ──► ready | clarify
                 "Michael" / "2019"        out_of_scope / rephrase        candidates          cache + rules
                                           end here, cache untouched
```

| File | Role |
|---|---|
| `app/build_gazetteer.py` | Reads all Driver, Constructor, Circuit and Race names **from the Neo4j graph** (read-only) and writes `data/gazetteer.json` |
| `app/gazetteer.py` | Builds the alias index and lists of renamed races |
| `app/entity_extractor.py` | Finds every candidate in one message; makes no decisions |
| `app/session.py` | Entity cache, follow-ups, choosing between candidates, clarifying questions |
| `eval/test_entities.py` | 49 checks (all pass), plus a live conversation with the real classifier |

## 1. What is extracted

| Entity | Accepted forms (examples) | Slot |
|---|---|---|
| Driver | full name, surname, driverRef, nickname: "Lewis Hamilton", "Hamilton", "Checo" | `driver`, `driver2` |
| Constructor | name, ref, compact alias, short name: "Red Bull", "redbull", "RBR", "mercedes amg", "Haas" | `constructor` |
| Circuit | name, short name, city, alias: "Silverstone", "Monza", "Monte Carlo", "Spa-Francorchamps", "COTA" | `circuit` |
| Race | Grand Prix name + year ("2019 German GP"), **or** circuit + year ("Monaco 2023") | `race` |
| Season / range | "2022", "between 2014 and 2021", "2014–2021", "since 2015", "before 2020" (→ to 2019), "the 1970s" | `season`, `year_from`, `year_to` |
| Pre-race values (prediction) | "starting P3", "from 6th on the grid", "qualified 5th", "qualifies on pole" | `grid`, `quali_pos` |
| References | "he/his", "they/that team", "that year", "that race", "there" | reuse the cache |

**Name rules**
* Surnames that are ordinary English words ("Hill", "May", "Hunt") only count when written with a capital
  letter, and not as the first word of a sentence. "May I ask…" does not find the driver Michael May.
* If a team and a driver share a name ("McLaren", "Brabham"), the team wins. The driver needs a full
  name ("Bruce McLaren").
* Renamed races are found: "Brazilian GP 2021" finds the "São Paulo Grand Prix 2021".

## 2. Ambiguity: ask, never guess
1. A name with several matches is first **narrowed by the year** in the question.
   "Schumacher in 2021" gives Mick; "Lewis in 2019" gives Hamilton, because Jackie Lewis raced in 1961–62.
2. **Strict rule (team decision): if several candidates remain, ALWAYS ask.** No automatic pick,
   even when one driver is far more famous. On the real graph, "Hamilton before 2020" asks
   *"1) Lewis Hamilton (2007–2024); 2) Duncan Hamilton (1951–1953)"*. Once the user answers, the
   driver is cached, so follow-ups ("And in 2021?") do not ask again. A full name ("Lewis Hamilton")
   never asks. *Alternatives considered:* picking a driver with ≥10× more races (with a note), a
   yes/no confirmation, and a hand-written default list. We chose the literal reading of the PDF
   ("ask the user instead of guessing").
3. The question lists every remaining candidate:
   *"'Schumacher' matches more than one driver. Which one do you mean? 1) Ralf (1997–2007); 2) Michael (1991–2012); 3) Mick (2021–2022)"*.
   The user can answer "Michael", "2" or "the second one".
3. The same rule applies to teams ("Lotus"), circuits ("Las Vegas" has two) and races
   (Silverstone hosted two races in 2020).
4. **Head-to-head takes exactly two drivers.** With three, it asks *"Which two should I compare?"*
   (Option A). With one, it asks *"Which driver should I compare Lando Norris with?"*

## 3. Missing entities
If the intent's required entities are missing (see `app/intents.py`), the assistant first checks the
cache. If the cache doesn't have them, it asks: *"Which driver do you mean?"*,
*"Which race should I predict? …"*, or *"Which year's German Grand Prix do you mean?"*.
The answer is combined with the original question, so the user does not have to retype it.

## 4. Entity cache (follow-ups)
* The message's own entities always win, and they **replace only their slot**.
* Cached entities are reused when:
  - the classifier marks the message as a **follow-up**:
    - "And in 2020?" keeps the driver or team and replaces the season.
    - "What about Norris?" keeps the season and replaces the driver.
    - "2021?" reuses the cached driver.
  - the message **refers** to them: "How many points did **he** score in 2019?"
  - a **required** entity is missing and the cache has it.
* A new season replaces a cached range, and vice versa.
* "And in 2020?" after a race question looks for the **same Grand Prix** in 2020.
* A new, unrelated question does **not** inherit old entities. "Who won the 2019 German GP?" asked right
  after a Hamilton question does not include Hamilton.
* **Out-of-scope, rephrase and clarification turns never change the cache.**
* The cache is returned with every turn (`Turn.cache`) so the interface can show it.

## 5. Output for Step 4
Each `ready` turn carries `params`, the Cypher parameters, e.g.
`{"driverId": 844, "raceId": 1013, "qualiPos": 1, "season": 2023}`. They are always passed as query
parameters, never pasted into the Cypher text.

## 6. Building the real gazetteer
```
# Neo4j running with the Milestone 2 graph, and config.txt (URI=, USERNAME=, PASSWORD=) in the project root:
.venv/Scripts/python app/build_gazetteer.py
# or, from the Kaggle CSV folder:
.venv/Scripts/python app/build_gazetteer.py --csv path/to/csvs
```
Built from the Milestone 2 graph: **861 drivers, 212 constructors, 77 circuits and 1,125 races
(1950–2024)**, with each driver's and team's active years and number of race entries.
If `data/gazetteer.json` is missing, the code falls back to `eval/fixture_gazetteer.json`, a small
hand-made **test fixture**.

Tests: `.venv/Scripts/python eval/test_entities.py --real --live` gives 49 fixture checks, 33 checks
on the real names, and a live conversation through the embedding classifier. **All 82 pass.**

## 7. Fixes from the Section 1 re-audit
| Bug | Fix |
|---|---|
| A full new question ("How many wins did Lewis Hamilton get between 2014 and 2020?") was taken as the answer to a pending "Which Hamilton?" and kept the old question's year | Only short replies (≤ 5 words: "Lewis", "2", "the first one") answer a pending choice |
| A missing race was filled from the cache even when the message named another year ("Who won in 2021?" after the 1995 Monaco GP reused that race / circuit) | A cached race or circuit is only reused if it fits the message's season and circuit; otherwise the assistant asks |
| Country names were not recognised ("Who won in Mexico in 2021?") | Countries (and UK/USA/UAE synonyms) map to their circuits; with a season, only circuits that held a race that year are kept ("Italy 2021" → asks Monza or Imola) |
| "Ferrari" matched the Imola circuit ("Autodromo Enzo e Dino Ferrari") | Short circuit aliases may not take a team's or driver's name |

Tests: `eval/test_entities.py --real --live` gives **88/88** checks.
