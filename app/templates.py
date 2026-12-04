"""Step 4 - the Cypher template library (PDF Section 2b).

Rules every template follows (checked by eval/test_templates.py):
  * fixed Cypher text; user values ONLY through $parameters (never concatenated)
  * Milestone 2 relationship directions:
        (Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)-[:IN_SEASON]->(Season)
        (Race)-[:AT_CIRCUIT]->(Circuit)
        (Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver)
        (Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)
        (Result)-[:HAS_STATUS]->(Status)
  * named columns; every template ends with LIMIT or an aggregation (small context for the LLM)
  * optional filters are written as ($p IS NULL OR ...), so one template answers many questions
  * when there is no data, a template returns NO rows (aggregations are grouped by an entity),
    which the retriever turns into "The knowledge graph has no data for that question."

Common definitions (same as Milestone 2):
  start      = a race entry whose status is not 'Did not qualify' / 'Did not prequalify' / 'Withdrew'
  win        = position 1;  podium = position 1-3
  classified = status 'Finished' or starting with '+' (e.g. '+1 Lap')
  points     = Grand Prix points only (sprints are not in the graph)

Data coverage (checked on the graph): pit stops 2011-2024, qualifying 1994-2024,
Q3 2006-2024, fastest laps 2004-2024, races 1950-2024.
"""
from dataclasses import dataclass, field

YEARS = "($yearFrom IS NULL OR race.year >= $yearFrom) AND ($yearTo IS NULL OR race.year <= $yearTo)"
DRIVER_NAME = "d.forename + ' ' + d.surname"
NOT_STARTED = "['Did not qualify', 'Did not prequalify', 'Withdrew']"
CLASSIFIED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"


@dataclass(frozen=True)
class Template:
    id: str
    intent: str
    description: str          # what it answers (shown in the retrieval trace)
    cypher: str
    params: tuple             # parameters the Cypher uses
    hops: str                 # graph path, for the report
    scope: str = ""           # what the figures cover / exclude (given to the LLM)
    graphical: bool = False   # rows are graph facts (entities + relations) -> UI subgraph
    tags: tuple = field(default_factory=tuple)


T = {}


def add(*args, **kw):
    t = Template(*args, **kw)
    T[t.id] = t


# ===================================================================== driver_performance
add("driver_stats", "driver_performance",
    "A driver's entries, starts, wins, podiums, points and average finish (season, range or career)",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)
WHERE {YEARS}
MATCH (res)-[:HAS_STATUS]->(st:Status)
RETURN {DRIVER_NAME} AS Driver,
       min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Entries,
       count(DISTINCT CASE WHEN NOT st.status IN {NOT_STARTED} THEN race END) AS Starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN race END) AS Podiums,
       sum(res.points) AS Points,
       round(avg(CASE WHEN NOT st.status IN {NOT_STARTED} THEN res.positionOrder END), 2) AS Avg_Finish
""", ("driverId", "yearFrom", "yearTo"),
    "Driver <-BY_DRIVER- Result -FOR_RACE-> Race; Result -HAS_STATUS-> Status (2 hops)",
    "Grand Prix results only (no sprints). Avg_Finish = average finishing order over starts.")

add("driver_at_circuit", "driver_performance",
    "A driver's record at one circuit: starts, wins, podiums, average finish, winning years",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)
      -[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}})
WHERE {YEARS}
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {NOT_STARTED}
RETURN {DRIVER_NAME} AS Driver, c.circuit_name AS Circuit,
       min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN race END) AS Podiums,
       round(avg(res.positionOrder), 2) AS Avg_Finish,
       collect(DISTINCT CASE WHEN res.position = 1 THEN race.year END) AS Winning_Years
""", ("driverId", "circuitId", "yearFrom", "yearTo"),
    "Driver <-BY_DRIVER- Result -FOR_RACE-> Race -AT_CIRCUIT-> Circuit (3 hops)",
    "Starts exclude DNQ / DNPQ / withdrawn entries (as in Milestone 2 query 4).",
    tags=("multi-entity",))

# ===================================================================== constructor_performance
add("constructor_stats", "constructor_performance",
    "A team's races, entries, wins, podiums, points and reliability (season, range or all time)",
    f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)
      -[:FOR_RACE]->(race:Race)
WHERE {YEARS}
MATCH (res)-[:HAS_STATUS]->(st:Status)
RETURN c.constructor_name AS Constructor,
       min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Races, count(res) AS Entries,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
       sum(res.points) AS Points,
       sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS Classified,
       round(toFloat(sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END)) / count(res), 3) AS Reliability
""", ("constructorId", "yearFrom", "yearTo"),
    "Constructor <-FOR_CONSTRUCTOR- Result -FOR_RACE-> Race; Result -HAS_STATUS-> Status (2 hops)",
    "Reliability = classified finishes / entries (as in Milestone 2 query 2). Grand Prix points only.")

add("constructor_at_circuit", "constructor_performance",
    "A team's record at one circuit: entries, wins, podiums, best finish",
    f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)
      -[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(ci:Circuit {{circuitId: $circuitId}})
WHERE {YEARS}
RETURN c.constructor_name AS Constructor, ci.circuit_name AS Circuit,
       min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Races, count(res) AS Entries,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
       min(res.position) AS Best_Finish
""", ("constructorId", "circuitId", "yearFrom", "yearTo"),
    "Constructor <-FOR_CONSTRUCTOR- Result -FOR_RACE-> Race -AT_CIRCUIT-> Circuit (3 hops)",
    "Best_Finish = best classified position.", tags=("multi-entity",))

# ===================================================================== head_to_head
add("h2h_finishes", "head_to_head",
    "Two drivers in the races both entered: who finished ahead, points (optionally as teammates)",
    f"""
MATCH (d1:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(race:Race)
      <-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2Id}})
WHERE {YEARS}
MATCH (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor), (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE $constructorId IS NULL OR (c1.constructorId = $constructorId AND c2.constructorId = $constructorId)
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Shared_Races,
       count(DISTINCT CASE WHEN c1 = c2 THEN race END) AS Races_As_Teammates,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS Driver_2_Ahead,
       sum(r1.points) AS Driver_1_Points, sum(r2.points) AS Driver_2_Points
""", ("driverId", "driver2Id", "constructorId", "yearFrom", "yearTo"),
    "Driver <-BY_DRIVER- Result -FOR_RACE-> Race <-FOR_RACE- Result -BY_DRIVER-> Driver; "
    "Result -FOR_CONSTRUCTOR-> Constructor (4 hops)",
    "Only races both drivers entered. 'Ahead' compares finishing order (positionOrder). "
    "Points are from those shared races only.", tags=("multi-entity",))

add("h2h_qualifying", "head_to_head",
    "Two drivers' qualifying battle in sessions both took part in",
    f"""
MATCH (d1:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(race:Race)
      <-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2Id}})
WHERE {YEARS}
MATCH (q1)-[:FOR_CONSTRUCTOR]->(c1:Constructor), (q2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE $constructorId IS NULL OR (c1.constructorId = $constructorId AND c2.constructorId = $constructorId)
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Shared_Sessions,
       sum(CASE WHEN q1.position < q2.position THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN q2.position < q1.position THEN 1 ELSE 0 END) AS Driver_2_Ahead
""", ("driverId", "driver2Id", "constructorId", "yearFrom", "yearTo"),
    "Driver <-BY_DRIVER- Qualifying -FOR_RACE-> Race <-FOR_RACE- Qualifying -BY_DRIVER-> Driver (4 hops)",
    "Qualifying data exists only from 1994.", tags=("multi-entity",))

# ===================================================================== race_circuit_facts
add("race_podium", "race_circuit_facts",
    "Winner and podium of one race",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor), (race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE res.positionOrder <= 3
RETURN race.year AS Season, race.name AS Race, ci.circuit_name AS Circuit,
       res.positionOrder AS Position, d.forename + ' ' + d.surname AS Driver,
       c.constructor_name AS Constructor, res.points AS Points
ORDER BY Position
LIMIT 3
""", ("raceId",),
    "Race <-FOR_RACE- Result -BY_DRIVER-> Driver; Result -FOR_CONSTRUCTOR-> Constructor; "
    "Race -AT_CIRCUIT-> Circuit (2 hops)", graphical=True)

add("driver_race_result", "race_circuit_facts",
    "One driver's result in one race (grid, finish, points, status)",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor), (res)-[:HAS_STATUS]->(st:Status)
RETURN race.year AS Season, race.name AS Race, d.forename + ' ' + d.surname AS Driver,
       c.constructor_name AS Constructor, res.grid AS Grid, res.position AS Position,
       res.positionText AS Position_Text, res.points AS Points, res.laps AS Laps, st.status AS Status
LIMIT 3
""", ("raceId", "driverId"),
    "Race <-FOR_RACE- Result -BY_DRIVER-> Driver; Result -HAS_STATUS-> Status (2 hops)",
    "Position is empty when the driver was not classified; Status says why. Grid 0 = pit-lane start.",
    graphical=True, tags=("multi-entity",))

add("circuit_info", "race_circuit_facts",
    "Where a circuit is, how many Grands Prix it hosted, first and last year",
    f"""
MATCH (ci:Circuit {{circuitId: $circuitId}})
OPTIONAL MATCH (ci)<-[:AT_CIRCUIT]-(race:Race)
WHERE {YEARS}
RETURN ci.circuit_name AS Circuit, ci.circuit_loc AS Location, ci.circuit_country AS Country,
       count(race) AS Races_Held, min(race.year) AS First_Race, max(race.year) AS Last_Race,
       collect(DISTINCT race.name)[0..5] AS Grand_Prix_Names
""", ("circuitId", "yearFrom", "yearTo"),
    "Circuit <-AT_CIRCUIT- Race (1 hop)", "World Championship rounds 1950-2024.")

# ===================================================================== qualifying_grid
add("driver_qualifying", "qualifying_grid",
    "A driver's poles, Q3 appearances, front rows and average qualifying position",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race:Race)
WHERE {YEARS}
RETURN {DRIVER_NAME} AS Driver, min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Sessions,
       sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS Poles,
       sum(CASE WHEN q.position <= 2 THEN 1 ELSE 0 END) AS Front_Rows,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS Q3_Appearances,
       round(avg(q.position), 2) AS Avg_Qualifying_Position
""", ("driverId", "yearFrom", "yearTo"),
    "Driver <-BY_DRIVER- Qualifying -FOR_RACE-> Race (2 hops)",
    "Qualifying data exists only from 1994. Pole = qualifying position 1 (not the grid, which "
    "penalties can change). Q3 exists only from 2006.")

add("race_qualifying", "qualifying_grid",
    "Qualifying order of one race (top 10, or one driver's session)",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE $driverId IS NULL OR d.driverId = $driverId
MATCH (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN race.year AS Season, race.name AS Race, q.position AS Qualifying_Position,
       d.forename + ' ' + d.surname AS Driver, c.constructor_name AS Constructor,
       q.q1 AS Q1, q.q2 AS Q2, q.q3 AS Q3
ORDER BY Qualifying_Position
LIMIT 10
""", ("raceId", "driverId"),
    "Race <-FOR_RACE- Qualifying -BY_DRIVER-> Driver; Qualifying -FOR_CONSTRUCTOR-> Constructor (2 hops)",
    "Qualifying data exists only from 1994.", graphical=True)

add("grid_gains", "qualifying_grid",
    "Drivers who gained the most places from grid to finish in one race",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.grid > 0 AND res.position IS NOT NULL
RETURN race.year AS Season, race.name AS Race, d.forename + ' ' + d.surname AS Driver,
       res.grid AS Grid, res.position AS Finish, res.grid - res.position AS Places_Gained
ORDER BY Places_Gained DESC, Finish
LIMIT 5
""", ("raceId",),
    "Race <-FOR_RACE- Result -BY_DRIVER-> Driver (1 hop each)",
    "Classified finishers only; pit-lane starters (grid 0) are excluded.", graphical=True)

add("grid_losses", "qualifying_grid",
    "Drivers who lost the most places from grid to finish in one race",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.grid > 0 AND res.position IS NOT NULL
RETURN race.year AS Season, race.name AS Race, d.forename + ' ' + d.surname AS Driver,
       res.grid AS Grid, res.position AS Finish, res.grid - res.position AS Places_Gained
ORDER BY Places_Gained ASC, Finish
LIMIT 5
""", ("raceId",),
    "Race <-FOR_RACE- Result -BY_DRIVER-> Driver (1 hop each)",
    "Classified finishers only (a retirement is not counted as lost places).", graphical=True)

# ===================================================================== pit_stops
add("race_fastest_stops", "pit_stops",
    "The fastest pit stops of one race",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
RETURN race.year AS Season, race.name AS Race, d.forename + ' ' + d.surname AS Driver,
       p.stop AS Stop, p.lap AS Lap, p.duration AS Duration
ORDER BY p.milliseconds ASC
LIMIT 5
""", ("raceId",),
    "Race <-FOR_RACE- PitStop -BY_DRIVER-> Driver (1 hop each)",
    "Pit-stop data exists only from 2011. Duration is the total pit-lane time in seconds, "
    "not the stationary time.", graphical=True)

add("race_slowest_stops", "pit_stops",
    "The slowest pit stops of one race",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
RETURN race.year AS Season, race.name AS Race, d.forename + ' ' + d.surname AS Driver,
       p.stop AS Stop, p.lap AS Lap, p.duration AS Duration
ORDER BY p.milliseconds DESC
LIMIT 5
""", ("raceId",),
    "Race <-FOR_RACE- PitStop -BY_DRIVER-> Driver (1 hop each)",
    "Pit-stop data exists only from 2011. Duration is the total pit-lane time; red-flag stops "
    "are written as minutes:seconds.", graphical=True)

add("race_stops_per_driver", "pit_stops",
    "How many pit stops each driver (or one driver) made in one race, and on which laps",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE $driverId IS NULL OR d.driverId = $driverId
WITH race, d, p ORDER BY p.lap
WITH race, d, count(p) AS Stops, collect(p.lap) AS Stop_Laps, min(p.milliseconds) AS fastest
RETURN race.year AS Season, race.name AS Race, d.forename + ' ' + d.surname AS Driver,
       Stops, Stop_Laps, round(fastest / 1000.0, 3) AS Fastest_Stop_s
ORDER BY Stops DESC, Driver
LIMIT 25
""", ("raceId", "driverId"),
    "Race <-FOR_RACE- PitStop -BY_DRIVER-> Driver (1 hop each)",
    "Pit-stop data exists only from 2011.", graphical=True, tags=("multi-entity",))

add("driver_avg_stops", "pit_stops",
    "A driver's average number of pit stops per race in a season / range",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(race:Race)
WHERE {YEARS}
WITH d, race, count(p) AS stops, min(p.milliseconds) AS fastest
RETURN {DRIVER_NAME} AS Driver, min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(race) AS Races_With_Stops, sum(stops) AS Total_Stops,
       round(avg(toFloat(stops)), 2) AS Avg_Stops_Per_Race,
       round(min(fastest) / 1000.0, 3) AS Fastest_Stop_s
""", ("driverId", "yearFrom", "yearTo"),
    "Driver <-BY_DRIVER- PitStop -FOR_RACE-> Race (2 hops)",
    "Pit-stop data exists only from 2011. Races in which the driver made no stop are not counted.")

# ===================================================================== season_history
add("season_leaders", "season_history",
    "Top Grand Prix points scorers (and their wins) in a season or range",
    f"""
MATCH (res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(se:Season)
WHERE {YEARS}
MATCH (res)-[:BY_DRIVER]->(d:Driver)
RETURN {DRIVER_NAME} AS Driver, sum(res.points) AS Points,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       min(se.year) AS First_Season, max(se.year) AS Last_Season
ORDER BY Points DESC, Wins DESC
LIMIT 5
""", ("yearFrom", "yearTo"),
    "Result -FOR_RACE-> Race -IN_SEASON-> Season; Result -BY_DRIVER-> Driver (2 hops)",
    "Grand Prix points summed from race results (no sprints). This is NOT the official "
    "championship table: dropped-score rules of past seasons are not applied.", graphical=True)

add("season_drivers", "season_history",
    "How many drivers raced in a season, and who",
    f"""
MATCH (res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(se:Season)
WHERE {YEARS}
MATCH (res)-[:BY_DRIVER]->(d:Driver)
WITH DISTINCT d ORDER BY d.surname, d.forename
RETURN count(d) AS Drivers, collect({DRIVER_NAME})[0..40] AS Driver_Names
""", ("yearFrom", "yearTo"),
    "Result -FOR_RACE-> Race -IN_SEASON-> Season; Result -BY_DRIVER-> Driver (2 hops)",
    "Every driver with at least one race entry (in older seasons this includes non-qualifiers). "
    "At most 40 names are listed.")

add("team_changes", "season_history",
    "Drivers whose primary team changed between two seasons",
    """
MATCH (res:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(se:Season)
WHERE se.year IN [$yearFrom, $yearTo]
MATCH (res)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, se.year AS yr, c, count(res) AS entries
ORDER BY d.driverId, yr, entries DESC, c.constructorId ASC
WITH d, yr, head(collect(c.constructorId)) AS cid, head(collect(c.constructor_name)) AS cname
WITH d,
     max(CASE WHEN yr = $yearFrom THEN cid END) AS fromId,
     max(CASE WHEN yr = $yearFrom THEN cname END) AS fromTeam,
     max(CASE WHEN yr = $yearTo THEN cid END) AS toId,
     max(CASE WHEN yr = $yearTo THEN cname END) AS toTeam
WHERE fromId IS NOT NULL AND toId IS NOT NULL AND fromId <> toId
RETURN d.forename + ' ' + d.surname AS Driver, fromTeam AS From_Team, toTeam AS To_Team
ORDER BY d.surname
LIMIT 30
""", ("yearFrom", "yearTo"),
    "Result -FOR_RACE-> Race -IN_SEASON-> Season; Result -BY_DRIVER-> Driver; "
    "Result -FOR_CONSTRUCTOR-> Constructor (2 hops)",
    "Primary team = the team with most entries that season (tie: lower constructorId), as in "
    "Milestone 2 query 5. Only drivers who raced in both seasons. A renamed team counts as a change.",
    graphical=True, tags=("multi-entity",))

add("season_calendar", "season_history",
    "Number of races in a season, the first and the last race, and the calendar",
    """
MATCH (race:Race)-[:IN_SEASON]->(se:Season {year: $yearFrom})
WITH se, race ORDER BY race.round
WITH se, collect(race) AS races
RETURN se.year AS Season, size(races) AS Races, head(races).name AS First_Race,
       last(races).name AS Last_Race,
       [r IN races | toString(r.round) + '. ' + r.name][0..25] AS Calendar
""", ("yearFrom",),
    "Race -IN_SEASON-> Season (1 hop)", "World Championship rounds only.")

# ===================================================================== fastest_laps
add("race_fastest_lap", "fastest_laps",
    "Who set the fastest lap in one race (top 3 by fastest-lap rank)",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.rank IS NOT NULL AND res.fastestLapTime IS NOT NULL
RETURN race.year AS Season, race.name AS Race, res.rank AS Fastest_Lap_Rank,
       d.forename + ' ' + d.surname AS Driver, res.fastestLapTime AS Lap_Time,
       res.fastestLap AS On_Lap, res.fastestLapSpeed AS Avg_Speed_kph
ORDER BY Fastest_Lap_Rank
LIMIT 3
""", ("raceId",),
    "Race <-FOR_RACE- Result -BY_DRIVER-> Driver (1 hop each)",
    "Fastest-lap data exists only from 2004.", graphical=True)

add("driver_fastest_laps", "fastest_laps",
    "How many fastest laps a driver set (season, range or career)",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)
WHERE {YEARS}
RETURN {DRIVER_NAME} AS Driver, min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Races,
       count(DISTINCT CASE WHEN res.rank IS NOT NULL THEN race END) AS Races_With_Lap_Data,
       count(DISTINCT CASE WHEN res.rank = 1 THEN race END) AS Fastest_Laps
""", ("driverId", "yearFrom", "yearTo"),
    "Driver <-BY_DRIVER- Result -FOR_RACE-> Race (2 hops)",
    "Fastest-lap data exists only from 2004; earlier races are not counted.")

add("circuit_lap_record", "fastest_laps",
    "The quickest race laps ever recorded at a circuit",
    f"""
MATCH (ci:Circuit {{circuitId: $circuitId}})<-[:AT_CIRCUIT]-(race:Race)<-[:FOR_RACE]-(res:Result)
      -[:BY_DRIVER]->(d:Driver)
WHERE res.fastestLapTime IS NOT NULL AND {YEARS}
WITH ci, race, res, d, split(res.fastestLapTime, ':') AS parts
WITH ci, race, res, d,
     CASE WHEN size(parts) = 2 THEN toInteger(parts[0]) * 60 + toFloat(parts[1])
          ELSE toFloat(parts[0]) END AS seconds
RETURN ci.circuit_name AS Circuit, race.year AS Season, race.name AS Race,
       d.forename + ' ' + d.surname AS Driver, res.fastestLapTime AS Lap_Time,
       res.fastestLapSpeed AS Avg_Speed_kph
ORDER BY seconds ASC
LIMIT 5
""", ("circuitId", "yearFrom", "yearTo"),
    "Circuit <-AT_CIRCUIT- Race <-FOR_RACE- Result -BY_DRIVER-> Driver (3 hops)",
    "Race laps only (not qualifying), from 2004. Track layouts changed over the years, so laps "
    "from different layouts are not directly comparable.", graphical=True)

add("circuit_fastest_lap_leaders", "fastest_laps",
    "Drivers with the most fastest laps at a circuit",
    f"""
MATCH (ci:Circuit {{circuitId: $circuitId}})<-[:AT_CIRCUIT]-(race:Race)<-[:FOR_RACE]-(res:Result)
      -[:BY_DRIVER]->(d:Driver)
WHERE res.rank = 1 AND {YEARS}
WITH ci, d, race ORDER BY race.year
RETURN ci.circuit_name AS Circuit, {DRIVER_NAME} AS Driver,
       count(DISTINCT race) AS Fastest_Laps, collect(race.year) AS Seasons
ORDER BY Fastest_Laps DESC, Driver
LIMIT 5
""", ("circuitId", "yearFrom", "yearTo"),
    "Circuit <-AT_CIRCUIT- Race <-FOR_RACE- Result -BY_DRIVER-> Driver (3 hops)",
    "Fastest-lap data exists only from 2004.", graphical=True)

# ===================================================================== prediction context (Section 4c)
# Pre-race graph facts for the podium explanation: ONLY races strictly before the scored race.
add("pre_driver_at_circuit", "podium_prediction",
    "Driver's record at the circuit BEFORE the scored race",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)
      -[:AT_CIRCUIT]->(ci:Circuit {{circuitId: $circuitId}})
WHERE race.date < date($beforeDate)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {NOT_STARTED}
RETURN {DRIVER_NAME} AS Driver, ci.circuit_name AS Circuit, count(DISTINCT race) AS Starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN race END) AS Podiums,
       min(res.position) AS Best_Finish, round(avg(res.positionOrder), 2) AS Avg_Finish
""", ("driverId", "circuitId", "beforeDate"),
    "Driver <-BY_DRIVER- Result -FOR_RACE-> Race -AT_CIRCUIT-> Circuit (3 hops)",
    "Only races strictly before the scored race.", tags=("prediction", "multi-entity"))

add("pre_driver_form", "podium_prediction",
    "Driver's last 5 results BEFORE the scored race",
    """
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)
WHERE race.date < date($beforeDate)
MATCH (res)-[:HAS_STATUS]->(st:Status)
RETURN race.date AS Date, race.name AS Race, res.grid AS Grid, res.positionText AS Finish,
       res.points AS Points, st.status AS Status
ORDER BY race.date DESC
LIMIT 5
""", ("driverId", "beforeDate"),
    "Driver <-BY_DRIVER- Result -FOR_RACE-> Race; Result -HAS_STATUS-> Status (2 hops)",
    "Only races strictly before the scored race.", graphical=True, tags=("prediction",))

add("pre_constructor_reliability", "podium_prediction",
    "Team's reliability over its last 40 entries BEFORE the scored race",
    f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)
      -[:FOR_RACE]->(race:Race)
WHERE race.date < date($beforeDate)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH c, race, res, st ORDER BY race.date DESC LIMIT 40
RETURN c.constructor_name AS Constructor, count(res) AS Entries,
       sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS Classified,
       round(toFloat(sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END)) / count(res), 3) AS Reliability,
       min(race.date) AS From_Date, max(race.date) AS To_Date
""", ("constructorId", "beforeDate"),
    "Constructor <-FOR_CONSTRUCTOR- Result -FOR_RACE-> Race; Result -HAS_STATUS-> Status (2 hops)",
    "Last 40 entries strictly before the scored race (two cars, so about 20 races).",
    tags=("prediction",))

add("race_entry_team", "podium_prediction",
    "The team a driver entered a race with (known before the race), the race date and circuit",
    """
MATCH (race:Race {raceId: $raceId})<-[:FOR_RACE]-(e)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE e:Qualifying OR e:Result
MATCH (e)-[:FOR_CONSTRUCTOR]->(c:Constructor), (race)-[:AT_CIRCUIT]->(ci:Circuit)
RETURN race.name AS Race, toString(race.date) AS Date, ci.circuitId AS CircuitId,
       c.constructorId AS ConstructorId, c.constructor_name AS Constructor
LIMIT 1
""", ("raceId", "driverId"),
    "Race <-FOR_RACE- Qualifying|Result -FOR_CONSTRUCTOR-> Constructor (2 hops)",
    "Used only to look up the team, date and circuit; no race result is read.", tags=("prediction",))

TEMPLATES = T
