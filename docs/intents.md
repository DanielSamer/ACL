# Step 1 — Intent Catalogue (Milestone 3)

An **intent** is a family of questions that the assistant recognises and routes to
one retrieval path. Each intent below has **4 different sub-questions** (different
information asked, not paraphrases). Each sub-question will become one Cypher
template in Step 4.

## Entity slots used by all intents

| Slot | Meaning | Example values |
|---|---|---|
| `driver` | a driver (full name or surname) | "Hamilton", "Lewis Hamilton" |
| `driver2` | second driver (comparisons only) | "Bottas" |
| `constructor` | a team (name or alias) | "redbull", "mercedes amg" |
| `circuit` | a circuit (name or city) | "Silverstone", "Monza", "Spa" |
| `race` | a Grand Prix name + year | "2019 German Grand Prix" |
| `season` | one year | 2022 |
| `year_from`, `year_to` | a year range ("between 2014 and 2021", "before 2020") | 2014 / 2021, None / 2019 |

## Data scope (what the graph covers)

* Seasons 1950–2024, **Grand Prix results only**: sprint results, standings tables and lap times are **not** in the graph.
* Fastest-lap fields (`rank`, `fastestLapTime`) exist only from about 2004. Pit-stop data exists only from 2011. `q2`/`q3` exist only in the modern knockout-qualifying era. (These are verified in Step 4.)
* "Points leader" means the most Grand Prix points summed from `Result.points`. This is **not** the official standings.

---

## The 10 intents

| # | Intent label | PDF table row | Required entities | Optional entities | New vs. M2? |
|---|---|---|---|---|---|
| 1 | `driver_performance` | Driver performance | driver | season / year range / circuit | Broader than M2-Q1 and M2-Q4 |
| 2 | `constructor_performance` | Constructor performance | constructor | season / year range / circuit | Broader than M2-Q2 |
| 3 | `head_to_head` | Head-to-head | driver, driver2 | constructor, season / year range | Generalises M2-Q3 |
| 4 | `race_circuit_facts` | Race and circuit facts | race **or** circuit | driver | **New** |
| 5 | `qualifying_grid` | Qualifying and grid | driver **or** race | season, circuit | **New** |
| 6 | `pit_stops` | Pit stops and strategy | race **or** (driver + season) | driver, constructor | **New** |
| 7 | `season_history` | Season and history | season (or two seasons) | — | Broader than M2-Q5 |
| 8 | `fastest_laps` | **Extra (our choice)** | race, driver **or** circuit | season | **New** |
| 9 | `podium_prediction` | Prediction path (Section 4) | driver, race | grid, qualifying position | **New** |
| 10 | `out_of_scope` | Refusal | — | — | **New** |

**Requirement check**

* ≥ 10 intents, one per table row, plus out-of-scope, prediction and one extra (fastest laps): ✅
* ≥ 3 intents cross ≥ 2 hops: `driver_performance` (Result→Race→Season / Circuit), `race_circuit_facts` (Result→Race→Circuit), `fastest_laps` (Result→Race→Circuit), `qualifying_grid` (Qualifying→Race→Season), `head_to_head` (Result→Race←Result): ✅
* ≥ 2 intents take more than one entity: `head_to_head` (driver + driver2), `driver_performance` (driver + circuit + years), `pit_stops` (driver + race), `fastest_laps` (driver + season): ✅
* ≥ 6 of 10 new compared with the 5 Milestone 2 queries: intents 4, 5, 6, 8, 9 and 10 are new. Intents 1, 2, 3 and 7 also go beyond M2 (podiums, career totals, any driver pair, points leader). ✅

---

## Intent details (4 different questions each)

### 1. `driver_performance`
How a single driver performed, optionally in a season, a year range or at a circuit.

| Sub-question | Example | Entities | Graph path |
|---|---|---|---|
| a. Season points & wins | "How many points and wins did Verstappen have in 2023?" | driver, season | Result→Race→Season, Result→Driver |
| b. Podium count | "How many podiums did Leclerc get in 2022?" | driver, season / range | Result→Race→Season |
| c. Record at a circuit | "How many wins did Hamilton have at Silverstone before 2020?" | driver, circuit, year_to | Result→Race→Circuit |
| d. Career totals | "What are Alonso's career wins, podiums and starts?" | driver | Result→Driver |

### 2. `constructor_performance`
How a team performed.

| Sub-question | Example | Entities | Graph path |
|---|---|---|---|
| a. Season points | "How many points did McLaren score in 2021?" | constructor, season | Result→Constructor, Result→Race→Season |
| b. Reliability over a period | "How reliable was Williams between 2014 and 2021?" | constructor, year range | Result→Status, Result→Race |
| c. Wins / podiums in a season | "How many races did Red Bull win in 2023?" | constructor, season | Result→Race→Season |
| d. Record at a circuit | "What is Ferrari's best finish at Monza since 2015?" | constructor, circuit, year_from | Result→Race→Circuit |

### 3. `head_to_head`
Two drivers compared in the races they both entered.

| Sub-question | Example | Entities | Graph path |
|---|---|---|---|
| a. Teammates, finishing ahead | "Who finished ahead more often, Norris or Ricciardo at McLaren?" | driver, driver2, constructor | Result→Race←Result, both →Constructor |
| b. Any two drivers in a season | "Did Verstappen or Hamilton finish ahead more often in 2021?" | driver, driver2, season | Result→Race→Season←…←Result |
| c. Qualifying battle | "Who out-qualified whom more, Leclerc or Sainz in 2022?" | driver, driver2, season | Qualifying→Race←Qualifying |
| d. Points comparison | "Who scored more points in 2020, Gasly or Albon?" | driver, driver2, season | Result→Race→Season |

### 4. `race_circuit_facts`
Facts about a specific race or circuit.

| Sub-question | Example | Entities | Graph path |
|---|---|---|---|
| a. Winner & podium of a race | "Who won the 2019 German Grand Prix?" | race | Result→Race→Season |
| b. A driver's result in a race | "Where did Russell finish at the 2022 Brazilian Grand Prix?" | driver, race | Result→Race, Result→Driver, Result→Status |
| c. Races held at a circuit | "How many Grands Prix have been held at Spa?" | circuit | Race→Circuit |
| d. Circuit location | "Where is the Interlagos circuit located?" | circuit | Circuit (+ Race→Circuit for its GP name) |

### 5. `qualifying_grid`
Qualifying sessions and starting grid.

| Sub-question | Example | Entities | Graph path |
|---|---|---|---|
| a. Pole positions | "How many poles did Verstappen take in 2023?" | driver, season | Qualifying→Race→Season |
| b. Q3 appearances | "How many times did Albon reach Q3 in 2023?" | driver, season | Qualifying→Race→Season |
| c. Grid-to-finish gains | "Which driver gained the most places from the grid at Monza in 2021?" | race (circuit + season) | Result→Race→Circuit |
| d. Qualifying order of a race | "Who was on pole for the 2022 Monaco Grand Prix?" | race | Qualifying→Race |

*Note:* qualifying position ≠ grid position (penalties), as found in Milestone 1 DE question 1.
"Pole" uses `Qualifying.position = 1`.

### 6. `pit_stops`
Pit-stop facts (data from 2011 onwards).

| Sub-question | Example | Entities | Graph path |
|---|---|---|---|
| a. Fastest stop in a race | "What was the fastest pit stop at the 2023 Qatar Grand Prix?" | race | PitStop→Race, PitStop→Driver |
| b. A driver's stops in a race | "How many times did Hamilton pit at the 2021 Abu Dhabi Grand Prix?" | driver, race | PitStop→Race |
| c. Average stops per race | "On average, how many stops per race did Norris make in 2023?" | driver, season | PitStop→Race→Season |
| d. Most stops in a race | "Which driver made the most pit stops at the 2022 Canadian Grand Prix?" | race | PitStop→Race |

### 7. `season_history`
Whole-season and between-season facts.

| Sub-question | Example | Entities | Graph path |
|---|---|---|---|
| a. Points leader | "Who scored the most points in 2016?" | season | Result→Race→Season |
| b. Drivers in a season | "How many drivers raced in 2020?" | season | Result→Race→Season |
| c. Team changes | "Which drivers changed teams between 2020 and 2021?" | two seasons | Result→Race→Season, Result→Constructor |
| d. Season calendar | "How many races were there in 2021 and which was the first?" | season | Race→Season, Race→Circuit |

### 8. `fastest_laps` (our extra intent)
Fastest laps: `Result.rank = 1` is the fastest lap of the race. Data exists from about 2004.

| Sub-question | Example | Entities | Graph path |
|---|---|---|---|
| a. Fastest lap of a race | "Who set the fastest lap at the 2021 Italian Grand Prix?" | race | Result→Race, Result→Driver |
| b. Driver's fastest-lap count | "How many fastest laps did Hamilton get in 2019?" | driver, season | Result→Race→Season |
| c. Lap record at a circuit | "What is the fastest race lap ever recorded at Silverstone?" | circuit | Result→Race→Circuit |
| d. Fastest-lap leaders at a circuit | "Which driver has the most fastest laps at Monza?" | circuit | Result→Race→Circuit, Result→Driver |

**Why this intent:** it uses graph fields that no other intent uses (`rank`,
`fastestLapTime`, `fastestLapSpeed`), so it is clearly new compared with Milestone 2.
Its vocabulary ("fastest lap", "lap record") is also distinctive for the classifiers.
It needs 2 hops and can take 2 entities.

### 9. `podium_prediction`
Routes the message to the prediction view (Section 4). No QA template is used. The
extracted entities pre-fill the form.

| Sub-question | Example | Entities |
|---|---|---|
| a. Plain prediction | "Predict Norris at the 2024 Miami Grand Prix." | driver, race |
| b. With a grid slot | "Will Leclerc make the podium at Monaco 2024 starting from P1?" | driver, race, grid |
| c. With a qualifying position | "Hamilton qualified 5th for Silverstone 2023. Podium chances?" | driver, race, quali_pos |
| d. Yes/no phrasing | "Can Piastri finish in the top three in Qatar 2023?" | driver, race |

### 10. `out_of_scope`
The reply is *"I don't have the knowledge to answer that."*, with no retrieval trace.

| Group | Example |
|---|---|
| F1, but not in the graph: standings tables, sprints | "What were the championship standings after round 5 of 2022?" |
| F1, but not in the graph: lap times, tyres, weather | "What tyres did Verstappen use in Abu Dhabi 2021?" |
| F1 opinion or future | "Who is the greatest driver of all time?" |
| Not F1 at all | "Who won the 2022 football World Cup?" |

---

## What is *not* an intent
**Follow-ups** ("And in 2020?", "What about Norris?") are not a separate intent.
They keep the cached intent and update only the entity slot they name. This is
handled in Steps 2–3 (classification + entity cache).
