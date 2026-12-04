# Step 4: Graph Retrieval Layer (PDF Section 2)

The retrieval layer is a **library of parameterised Cypher templates**. The language model never
writes Cypher. Each question is routed to one template, the extracted entities (Step 3) are passed as
**query parameters**, and the template returns **named columns**, ending with `LIMIT` or an
aggregation.

| File | Role |
|---|---|
| `app/templates.py` | 25 question-answering templates + 4 prediction-context templates (Section 4c) |
| `app/retrieval.py` | Chooses the template, prepares the parameters, runs it; empty result → *"The knowledge graph has no data for that question."* |
| `app/graph.py` | Read-only Neo4j access (credentials from `config.txt`, git-ignored) |
| `eval/test_templates.py` | 84 checks: static rules, every template on the graph, cross-check with Milestone 2, empty results, end-to-end |

## 1. Rules every template follows (checked automatically)
* **Parameters only:** user values are never concatenated into Cypher (`{driverId: $driverId}`, `$yearFrom`, …).
* **Milestone 2 directions:** `(Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)`, `(Race)-[:AT_CIRCUIT]->(Circuit)`,
  `(Race)-[:IN_SEASON]->(Season)`, `(…)-[:BY_DRIVER]->(Driver)`, `(…)-[:FOR_CONSTRUCTOR]->(Constructor)`,
  `(Result)-[:HAS_STATUS]->(Status)`. The schema is **unchanged**; all queries are read-only.
* **Named columns**, and every template ends with `LIMIT` or an aggregation.
* **One template, many questions:** optional filters are written as `($yearFrom IS NULL OR race.year >= $yearFrom)`,
  so the same template answers a season, a range ("between 2014 and 2021", "before 2020") or a whole career.
* **No data:** a template returns no rows when nothing matches (aggregations are grouped by an entity), and the
  retriever answers *"The knowledge graph has no data for that question."* The LLM is not asked to fill the gap.

Definitions shared with Milestone 2: **start** = entry not *Did not qualify / Did not prequalify / Withdrew*;
**win** = position 1; **podium** = position 1–3; **classified** = status *Finished* or *+N Laps*;
**points** = Grand Prix points only (sprints are not in the graph).

## 2. Data coverage (measured on the graph)
| Data | Years | Effect |
|---|---|---|
| Races, results | 1950–2024 | all question types |
| Qualifying | 1994–2024 | poles, Q3, qualifying battles start in 1994 |
| Q3 | 2006–2024 | knockout qualifying only |
| Fastest laps (`rank`, `fastestLapTime`) | 2004–2024 | fastest-lap questions start in 2004 |
| Pit stops | 2011–2024 (285 races) | pit-stop questions start in 2011 |

Each template carries a **scope** note (e.g. *"Pit-stop data exists only from 2011"*) that is passed to the
LLM, so it can state what the figures cover (PDF 3a).

## 3. Templates per intent

| Intent | Template | Answers | Parameters | Graph path |
|---|---|---|---|---|
| `driver_performance` | `driver_stats` | A driver's entries, starts, wins, podiums, points and average finish (season, range or career) | $driverId, $yearFrom, $yearTo | Driver <-BY_DRIVER- Result -FOR_RACE-> Race; Result -HAS_STATUS-> Status (2 hops) |
| `driver_performance` | `driver_at_circuit` | A driver's record at one circuit: starts, wins, podiums, average finish, winning years | $driverId, $circuitId, $yearFrom, $yearTo | Driver <-BY_DRIVER- Result -FOR_RACE-> Race -AT_CIRCUIT-> Circuit (3 hops) |
| `constructor_performance` | `constructor_stats` | A team's races, entries, wins, podiums, points and reliability (season, range or all time) | $constructorId, $yearFrom, $yearTo | Constructor <-FOR_CONSTRUCTOR- Result -FOR_RACE-> Race; Result -HAS_STATUS-> Status (2 hops) |
| `constructor_performance` | `constructor_at_circuit` | A team's record at one circuit: entries, wins, podiums, best finish | $constructorId, $circuitId, $yearFrom, $yearTo | Constructor <-FOR_CONSTRUCTOR- Result -FOR_RACE-> Race -AT_CIRCUIT-> Circuit (3 hops) |
| `head_to_head` | `h2h_finishes` | Two drivers in the races both entered: who finished ahead, points (optionally as teammates) | $driverId, $driver2Id, $constructorId, $yearFrom, $yearTo | Driver <-BY_DRIVER- Result -FOR_RACE-> Race <-FOR_RACE- Result -BY_DRIVER-> Driver; Result -FOR_CONSTRUCTOR-> Constructor (4 hops) |
| `head_to_head` | `h2h_qualifying` | Two drivers' qualifying battle in sessions both took part in | $driverId, $driver2Id, $constructorId, $yearFrom, $yearTo | Driver <-BY_DRIVER- Qualifying -FOR_RACE-> Race <-FOR_RACE- Qualifying -BY_DRIVER-> Driver (4 hops) |
| `race_circuit_facts` | `race_podium` | Winner and podium of one race | $raceId | Race <-FOR_RACE- Result -BY_DRIVER-> Driver; Result -FOR_CONSTRUCTOR-> Constructor; Race -AT_CIRCUIT-> Circuit (2 hops) |
| `race_circuit_facts` | `driver_race_result` | One driver's result in one race (grid, finish, points, status) | $raceId, $driverId | Race <-FOR_RACE- Result -BY_DRIVER-> Driver; Result -HAS_STATUS-> Status (2 hops) |
| `race_circuit_facts` | `circuit_info` | Where a circuit is, how many Grands Prix it hosted, first and last year | $circuitId, $yearFrom, $yearTo | Circuit <-AT_CIRCUIT- Race (1 hop) |
| `qualifying_grid` | `driver_qualifying` | A driver's poles, Q3 appearances, front rows and average qualifying position | $driverId, $yearFrom, $yearTo | Driver <-BY_DRIVER- Qualifying -FOR_RACE-> Race (2 hops) |
| `qualifying_grid` | `race_qualifying` | Qualifying order of one race (top 10, or one driver's session) | $raceId, $driverId | Race <-FOR_RACE- Qualifying -BY_DRIVER-> Driver; Qualifying -FOR_CONSTRUCTOR-> Constructor (2 hops) |
| `qualifying_grid` | `grid_gains` | Drivers who gained the most places from grid to finish in one race | $raceId | Race <-FOR_RACE- Result -BY_DRIVER-> Driver (1 hop each) |
| `qualifying_grid` | `grid_losses` | Drivers who lost the most places from grid to finish in one race | $raceId | Race <-FOR_RACE- Result -BY_DRIVER-> Driver (1 hop each) |
| `pit_stops` | `race_fastest_stops` | The fastest pit stops of one race | $raceId | Race <-FOR_RACE- PitStop -BY_DRIVER-> Driver (1 hop each) |
| `pit_stops` | `race_slowest_stops` | The slowest pit stops of one race | $raceId | Race <-FOR_RACE- PitStop -BY_DRIVER-> Driver (1 hop each) |
| `pit_stops` | `race_stops_per_driver` | How many pit stops each driver (or one driver) made in one race, and on which laps | $raceId, $driverId | Race <-FOR_RACE- PitStop -BY_DRIVER-> Driver (1 hop each) |
| `pit_stops` | `driver_avg_stops` | A driver's average number of pit stops per race in a season / range | $driverId, $yearFrom, $yearTo | Driver <-BY_DRIVER- PitStop -FOR_RACE-> Race (2 hops) |
| `season_history` | `season_leaders` | Top Grand Prix points scorers (and their wins) in a season or range | $yearFrom, $yearTo | Result -FOR_RACE-> Race -IN_SEASON-> Season; Result -BY_DRIVER-> Driver (2 hops) |
| `season_history` | `season_drivers` | How many drivers raced in a season, and who | $yearFrom, $yearTo | Result -FOR_RACE-> Race -IN_SEASON-> Season; Result -BY_DRIVER-> Driver (2 hops) |
| `season_history` | `team_changes` | Drivers whose primary team changed between two seasons | $yearFrom, $yearTo | Result -FOR_RACE-> Race -IN_SEASON-> Season; Result -BY_DRIVER-> Driver; Result -FOR_CONSTRUCTOR-> Constructor (2 hops) |
| `season_history` | `season_calendar` | Number of races in a season, the first and the last race, and the calendar | $yearFrom | Race -IN_SEASON-> Season (1 hop) |
| `fastest_laps` | `race_fastest_lap` | Who set the fastest lap in one race (top 3 by fastest-lap rank) | $raceId | Race <-FOR_RACE- Result -BY_DRIVER-> Driver (1 hop each) |
| `fastest_laps` | `driver_fastest_laps` | How many fastest laps a driver set (season, range or career) | $driverId, $yearFrom, $yearTo | Driver <-BY_DRIVER- Result -FOR_RACE-> Race (2 hops) |
| `fastest_laps` | `circuit_lap_record` | The quickest race laps ever recorded at a circuit | $circuitId, $yearFrom, $yearTo | Circuit <-AT_CIRCUIT- Race <-FOR_RACE- Result -BY_DRIVER-> Driver (3 hops) |
| `fastest_laps` | `circuit_fastest_lap_leaders` | Drivers with the most fastest laps at a circuit | $circuitId, $yearFrom, $yearTo | Circuit <-AT_CIRCUIT- Race <-FOR_RACE- Result -BY_DRIVER-> Driver (3 hops) |
| `podium_prediction` | `pre_driver_at_circuit` | Driver's record at the circuit BEFORE the scored race | $driverId, $circuitId, $beforeDate | Driver <-BY_DRIVER- Result -FOR_RACE-> Race -AT_CIRCUIT-> Circuit (3 hops) |
| `podium_prediction` | `pre_driver_form` | Driver's last 5 results BEFORE the scored race | $driverId, $beforeDate | Driver <-BY_DRIVER- Result -FOR_RACE-> Race; Result -HAS_STATUS-> Status (2 hops) |
| `podium_prediction` | `pre_constructor_reliability` | Team's reliability over its last 40 entries BEFORE the scored race | $constructorId, $beforeDate | Constructor <-FOR_CONSTRUCTOR- Result -FOR_RACE-> Race; Result -HAS_STATUS-> Status (2 hops) |
| `podium_prediction` | `race_entry_team` | The team a driver entered a race with (known before the race), the race date and circuit | $raceId, $driverId | Race <-FOR_RACE- Qualifying|Result -FOR_CONSTRUCTOR-> Constructor (2 hops) |

**Requirement check (PDF 2a)**
* 8 question-type intents, all covered by templates; `out_of_scope` has no template (refusal), and
  `podium_prediction` goes to the prediction path (its 4 templates are the pre-race graph facts for Section 4c).
* ≥ 3 intents cross ≥ 2 hops: all 8 do. The longest paths are `h2h_finishes` / `h2h_qualifying` (4 hops)
  and `driver_at_circuit`, `constructor_at_circuit`, `circuit_lap_record` (3 hops).
* ≥ 2 intents take more than one entity: driver + circuit, constructor + circuit, two drivers + team,
  driver + race, two seasons (team changes).
* ≥ 6 new relative to the 5 Milestone 2 queries: race/circuit facts, qualifying/grid, pit stops,
  fastest laps (+ out-of-scope and prediction) are entirely new; the other four intents go beyond the
  Milestone 2 queries.

## 4. How a template is chosen (`retrieval.select_template`)
| Intent | Rule |
|---|---|
| driver / constructor performance | circuit given → `*_at_circuit`, otherwise `*_stats` |
| head_to_head | "qualif…", "pole", "out-qualified" → `h2h_qualifying`, otherwise `h2h_finishes` |
| race_circuit_facts | race + driver → `driver_race_result`; race → `race_podium`; circuit → `circuit_info` |
| qualifying_grid | race + "lost / dropped" → `grid_losses`; race + "gained / places" → `grid_gains`; race → `race_qualifying`; driver → `driver_qualifying` |
| pit_stops | race + "slowest" → `race_slowest_stops`; race + "fastest" → `race_fastest_stops`; race → `race_stops_per_driver`; driver (+ season) → `driver_avg_stops` |
| season_history | "changed / switched / joined teams" → `team_changes`; "how many / which drivers" → `season_drivers`; "calendar / first / last race" → `season_calendar`; otherwise `season_leaders` |
| fastest_laps | race → `race_fastest_lap`; driver → `driver_fastest_laps`; circuit + "most / how many" → `circuit_fastest_lap_leaders`; circuit → `circuit_lap_record` |

A single season becomes a one-year range. "Which drivers changed teams going into 2022?" compares 2021 with 2022.

## 5. Results: the 4 different questions of each intent (from Step 1)
Each question was run end to end (fresh session → entities → template → Neo4j).
`eval/results/subquestion_results.csv` holds the full rows.

| Intent | Example question | Template | Result (first row) |
|---|---|---|---|
| `driver_performance` | How many points and wins did Verstappen have in 2023? | `driver_stats` | {"Driver": "Max Verstappen", "First_Season": 2023, "Last_Season": 2023, "Entries": 22, "Starts": 22, "Wins": 19, "Podium… |
| `driver_performance` | How many podiums did Leclerc get in 2022? | `driver_stats` | {"Driver": "Charles Leclerc", "First_Season": 2022, "Last_Season": 2022, "Entries": 22, "Starts": 22, "Wins": 3, "Podium… |
| `driver_performance` | How many wins did Hamilton have at Silverstone before 2020? | `-` | asks: Lewis Hamilton or Duncan Hamilton? (strict ambiguity rule, Step 3) |
| `driver_performance` | What are Alonso's career wins, podiums and starts? | `driver_stats` | {"Driver": "Fernando Alonso", "First_Season": 2001, "Last_Season": 2024, "Entries": 404, "Starts": 402, "Wins": 32, "Pod… |
| `constructor_performance` | How many points did McLaren score in 2021? | `constructor_stats` | {"Constructor": "McLaren", "First_Season": 2021, "Last_Season": 2021, "Races": 22, "Entries": 44, "Wins": 1, "Podiums": … |
| `constructor_performance` | How reliable was Williams between 2014 and 2021? | `constructor_stats` | {"Constructor": "Williams", "First_Season": 2014, "Last_Season": 2021, "Races": 160, "Entries": 320, "Wins": 0, "Podiums… |
| `constructor_performance` | How many races did Red Bull win in 2023? | `constructor_stats` | {"Constructor": "Red Bull", "First_Season": 2023, "Last_Season": 2023, "Races": 22, "Entries": 44, "Wins": 21, "Podiums"… |
| `constructor_performance` | What is Ferrari's best finish at Monza since 2015? | `constructor_at_circuit` | {"Constructor": "Ferrari", "Circuit": "Autodromo Nazionale di Monza", "First_Season": 2015, "Last_Season": 2024, "Races"… |
| `head_to_head` | Who finished ahead more often, Norris or Ricciardo at McLaren? | `h2h_finishes` | {"Driver_1": "Lando Norris", "Driver_2": "Daniel Ricciardo", "First_Season": 2021, "Last_Season": 2022, "Shared_Races": … |
| `head_to_head` | Did Verstappen or Hamilton finish ahead more often in 2021? | `h2h_finishes` | {"Driver_1": "Max Verstappen", "Driver_2": "Lewis Hamilton", "First_Season": 2021, "Last_Season": 2021, "Shared_Races": … |
| `head_to_head` | Who out-qualified whom more, Leclerc or Sainz in 2022? | `h2h_qualifying` | {"Driver_1": "Charles Leclerc", "Driver_2": "Carlos Sainz", "First_Season": 2022, "Last_Season": 2022, "Shared_Sessions"… |
| `head_to_head` | Who scored more points in 2020, Gasly or Albon? | `h2h_finishes` | {"Driver_1": "Pierre Gasly", "Driver_2": "Alexander Albon", "First_Season": 2020, "Last_Season": 2020, "Shared_Races": 1… |
| `race_circuit_facts` | Who won the 2019 German Grand Prix? | `race_podium` | {"Season": 2019, "Race": "German Grand Prix", "Circuit": "Hockenheimring", "Position": 1, "Driver": "Max Verstappen", "C… |
| `race_circuit_facts` | Where did Russell finish at the 2022 Brazilian Grand Prix? | `driver_race_result` | {"Season": 2022, "Race": "São Paulo Grand Prix", "Driver": "George Russell", "Constructor": "Mercedes", "Grid": 1, "Posi… |
| `race_circuit_facts` | How many Grands Prix have been held at Spa? | `circuit_info` | {"Circuit": "Circuit de Spa-Francorchamps", "Location": "Spa", "Country": "Belgium", "Races_Held": 57, "First_Race": 195… |
| `race_circuit_facts` | Where is the Interlagos circuit located? | `circuit_info` | {"Circuit": "Autódromo José Carlos Pace", "Location": "São Paulo", "Country": "Brazil", "Races_Held": 41, "First_Race": … |
| `qualifying_grid` | How many poles did Verstappen take in 2023? | `driver_qualifying` | {"Driver": "Max Verstappen", "First_Season": 2023, "Last_Season": 2023, "Sessions": 22, "Poles": 13, "Front_Rows": 16, "… |
| `qualifying_grid` | How many times did Albon reach Q3 in 2023? | `driver_qualifying` | {"Driver": "Alexander Albon", "First_Season": 2023, "Last_Season": 2023, "Sessions": 22, "Poles": 0, "Front_Rows": 0, "Q… |
| `qualifying_grid` | Which driver gained the most places from the grid at Monza in 2021? | `grid_gains` | Season=2021, Race=Italian Grand Prix, Driver=Valtteri Bottas, Grid=19, Finish=3, Places_Gained=16 |
| `qualifying_grid` | Who was on pole for the 2022 Monaco Grand Prix? | `race_qualifying` | {"Season": 2022, "Race": "Monaco Grand Prix", "Qualifying_Position": 1, "Driver": "Charles Leclerc", "Constructor": "Fer… |
| `pit_stops` | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `race_fastest_stops` | Season=2023, Race=Qatar Grand Prix, Driver=Oscar Piastri, Stop=3, Lap=43, Duration=27.489 |
| `pit_stops` | How many times did Hamilton pit at the 2021 Abu Dhabi Grand Prix? | `race_stops_per_driver` | Season=2021, Race=Abu Dhabi Grand Prix, Driver=Lewis Hamilton, Stops=1, Fastest_Stop_s=21.595 |
| `pit_stops` | On average, how many stops per race did Norris make in 2023? | `driver_avg_stops` | {"Driver": "Lando Norris", "First_Season": 2023, "Last_Season": 2023, "Races_With_Stops": 21, "Total_Stops": 52, "Avg_St… |
| `pit_stops` | Which driver made the most pit stops at the 2022 Canadian Grand Prix? | `race_stops_per_driver` | Season=2022, Race=Canadian Grand Prix, Driver=Alexander Albon, Stops=2, Fastest_Stop_s=23.53 |
| `season_history` | Who scored the most points in 2016? | `season_leaders` | Driver=Nico Rosberg, Points=385.0, Wins=9, First_Season=2016, Last_Season=2016 |
| `season_history` | How many drivers raced in 2020? | `season_drivers` | {"Drivers": 23, "Driver_Names": ["Jack Aitken", "Alexander Albon", "Valtteri Bottas", "Pietro Fittipaldi", "Pierre Gasly… |
| `season_history` | Which drivers changed teams between 2020 and 2021? | `team_changes` | Driver=Esteban Ocon, From_Team=Renault, To_Team=Alpine F1 Team |
| `season_history` | How many races were there in 2021 and which was the first? | `season_calendar` | {"Season": 2021, "Races": 22, "First_Race": "Bahrain Grand Prix", "Last_Race": "Abu Dhabi Grand Prix", "Calendar": ["1. … |
| `fastest_laps` | Who set the fastest lap at the 2021 Italian Grand Prix? | `race_fastest_lap` | {"Season": 2021, "Race": "Italian Grand Prix", "Fastest_Lap_Rank": 1, "Driver": "Daniel Ricciardo", "Lap_Time": "1:24.81… |
| `fastest_laps` | How many fastest laps did Hamilton get in 2019? | `driver_fastest_laps` | Driver=Lewis Hamilton, First_Season=2019, Last_Season=2019, Races=21, Races_With_Lap_Data=21, Fastest_Laps=6 |
| `fastest_laps` | What is the fastest race lap ever recorded at Silverstone? | `circuit_lap_record` | {"Circuit": "Silverstone Circuit", "Season": 2004, "Race": "British Grand Prix", "Driver": "Michael Schumacher", "Lap_Ti… |
| `fastest_laps` | Which driver has the most fastest laps at Monza? | `circuit_fastest_lap_leaders` | Circuit=Autodromo Nazionale di Monza, Driver=Lewis Hamilton, Fastest_Laps=7 |

**31 / 32** sub-questions return data directly. The remaining one first asks which Hamilton is meant
(your strict ambiguity rule), then answers.

## 6. Correctness: same numbers as the Milestone 2 queries
Where a template answers a Milestone 2 verification question, the test runs both and compares them:

| Milestone 2 query | Template | Result |
|---|---|---|
| 1. 2021 points and wins | `season_leaders` (2021) | identical points and wins for the top 5 |
| 2. Reliability 2014–2021 | `constructor_stats` (Williams) | identical entries, classified, reliability |
| 3. Hamilton vs Bottas | `h2h_finishes` (at Mercedes) | identical shared races and ahead counts |
| 4. Monaco before 2020 | `driver_at_circuit` (Hamilton) | identical starts, wins, average finish |
| 5. Team changes 2020→2021 | `team_changes` | identical list of drivers |

## 7. Empty results
| Case | Template | Reply |
|---|---|---|
| Pit stops at the 1995 Monaco GP | `race_fastest_stops` | no data (pit stops start in 2011) |
| Fastest lap at the 1995 Monaco GP | `race_fastest_lap` | no data (fastest laps start in 2004) |
| Norris in 2010 | `driver_stats` | no data |
| Drivers in 2030 | `season_drivers` | no data |
| Hamilton vs Norris as McLaren teammates | `h2h_finishes` | no data (never teammates) |

## 8. Prediction context templates (used in Section 4)
`race_entry_team` (the driver's team, race date and circuit), `pre_driver_at_circuit`, `pre_driver_form`
(last 5 results) and `pre_constructor_reliability` (last 40 entries). All are restricted to races
**strictly before** the scored race (`race.date < date($beforeDate)`), as PDF 4c requires.

## 9. Known limitations
* "Points leader" sums Grand Prix points from results. It is not the official standings (no dropped
  scores, no sprints).
* Lap records compare laps across track layout changes.
* Pit-stop *duration* is the total pit-lane time, not the stationary time.
* `h2h_finishes` points are from the shared races only.
* `season_drivers` lists at most 40 names (to keep the LLM context small).
* Latency: about 100–320 ms per template on Neo4j Aura (`eval/results/template_runs.csv`).
