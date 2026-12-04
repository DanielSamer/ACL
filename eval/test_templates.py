"""Step 4 tests: Cypher templates, routing, empty results, end-to-end retrieval.

Run:  .venv/Scripts/python eval/test_templates.py          (needs Neo4j + config.txt)
      .venv/Scripts/python eval/test_templates.py --show   (also print the first rows)

1. static checks on every template (parameters only, LIMIT/aggregation, named columns,
   Milestone 2 relationship directions)
2. every template runs on the graph with real ids and returns rows
3. cross-check: templates that answer a Milestone 2 verification question give the SAME numbers
   as the Milestone 2 queries in queries.txt
4. empty results -> NO_DATA_MESSAGE
5. end-to-end: question -> session (intent + entities) -> template -> rows
Writes eval/results/template_runs.csv (template, params, rows, latency) for the report.
"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))

from graph import Graph                                  # noqa: E402
from intent_common import FOLLOWUP, OK, IntentResult     # noqa: E402
from intents import INTENTS                              # noqa: E402
from retrieval import NO_DATA_MESSAGE, Retriever, select_template  # noqa: E402
from templates import TEMPLATES                          # noqa: E402

SHOW = "--show" in sys.argv
results = []


def check(name, cond, detail=""):
    cond = bool(cond)
    results.append(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + ("" if cond else f"   <-- {detail}"))


# ------------------------------------------------------------------ 1. static checks
print("== 1. Static checks on every template")
AGG = re.compile(r"\b(count|sum|avg|min|max|collect|size)\s*\(", re.I)
ALLOWED_RELS = {("Result", "FOR_RACE", "Race"), ("Qualifying", "FOR_RACE", "Race"),
                ("PitStop", "FOR_RACE", "Race"), ("Race", "AT_CIRCUIT", "Circuit"),
                ("Race", "IN_SEASON", "Season"), ("Result", "BY_DRIVER", "Driver"),
                ("Qualifying", "BY_DRIVER", "Driver"), ("PitStop", "BY_DRIVER", "Driver"),
                ("Result", "FOR_CONSTRUCTOR", "Constructor"),
                ("Qualifying", "FOR_CONSTRUCTOR", "Constructor"), ("Result", "HAS_STATUS", "Status")}
REL_TYPES = {r for _, r, _ in ALLOWED_RELS}
for t in TEMPLATES.values():
    c = t.cypher
    tail = c.strip().splitlines()[-1]
    ret = c[c.rfind("RETURN"):]
    ends_ok = tail.startswith("LIMIT") or bool(AGG.search(ret))
    used = set(re.findall(r"\$(\w+)", c))
    named = all(" AS " in item or "." not in item
                for item in re.split(r",\s*(?![^\[\(]*[\]\)])", ret[6:].split("ORDER BY")[0]))
    rels = set(re.findall(r":([A-Z_]+)\]", c))
    ok = ends_ok and used == set(t.params) and named and rels <= REL_TYPES and "+ $" not in c
    check(f"{t.id:28s} LIMIT/aggregation={ends_ok} params={sorted(used)} named={named}", ok,
          (tail, used ^ set(t.params), rels - REL_TYPES))

# relationship direction: every '-[:REL]->' / '<-[:REL]-' between labelled nodes must be allowed
dir_bad = []
for t in TEMPLATES.values():
    flat = re.sub(r"\s+", " ", t.cypher)
    for a, rel, b in re.findall(r"\((?:\w+)?:(\w+)[^)]*\)-\[:(\w+)\]->\((?:\w+)?:(\w+)", flat):
        if (a, rel, b) not in ALLOWED_RELS:
            dir_bad.append((t.id, a, rel, b))
    for b, rel, a in re.findall(r"\((?:\w+)?:(\w+)[^)]*\)<-\[:(\w+)\]-\((?:\w+)?:(\w+)", flat):
        if (a, rel, b) not in ALLOWED_RELS:
            dir_bad.append((t.id, a, rel, b))
check("all labelled relationships follow the Milestone 2 directions", not dir_bad, dir_bad)

# requirement counts (PDF 2a)
qa = [t for t in TEMPLATES.values() if "prediction" not in t.tags]
intents_with_templates = {t.intent for t in qa}
check(f"every question-type intent has templates ({len(intents_with_templates)} intents, "
      f"{len(qa)} QA templates)",
      intents_with_templates == {i.label for i in INTENTS} - {"podium_prediction", "out_of_scope"})
multi_hop = {t.intent for t in qa if re.search(r"\((\d) hops\)", t.hops)
             and int(re.search(r"\((\d) hops\)", t.hops).group(1)) >= 2}
check(f">= 3 intents use >= 2-hop templates: {sorted(multi_hop)}", len(multi_hop) >= 3)
multi_ent = {t.intent for t in qa if "multi-entity" in t.tags}
check(f">= 2 intents take more than one entity: {sorted(multi_ent)}", len(multi_ent) >= 2)

# ------------------------------------------------------------------ 2. run every template
print("\n== 2. Every template on the graph (real ids)")
g = Graph()
R = Retriever(g)
rid = lambda q, p=None: g.run(q, p or {})[0][0]["id"]       # noqa: E731
IDS = dict(
    ham=rid("MATCH (d:Driver {driverRef:'hamilton'}) RETURN d.driverId AS id"),
    bot=rid("MATCH (d:Driver {driverRef:'bottas'}) RETURN d.driverId AS id"),
    ver=rid("MATCH (d:Driver {driverRef:'max_verstappen'}) RETURN d.driverId AS id"),
    nor=rid("MATCH (d:Driver {driverRef:'norris'}) RETURN d.driverId AS id"),
    ric=rid("MATCH (d:Driver {driverRef:'ricciardo'}) RETURN d.driverId AS id"),
    mer=rid("MATCH (c:Constructor {constructorRef:'mercedes'}) RETURN c.constructorId AS id"),
    mcl=rid("MATCH (c:Constructor {constructorRef:'mclaren'}) RETURN c.constructorId AS id"),
    wil=rid("MATCH (c:Constructor {constructorRef:'williams'}) RETURN c.constructorId AS id"),
    sil=rid("MATCH (c:Circuit {circuitRef:'silverstone'}) RETURN c.circuitId AS id"),
    mon=rid("MATCH (c:Circuit {circuitId: 6}) RETURN c.circuitId AS id"),
    monza=rid("MATCH (c:Circuit {circuitRef:'monza'}) RETURN c.circuitId AS id"),
    ger19=rid("MATCH (r:Race {year:2019, name:'German Grand Prix'}) RETURN r.raceId AS id"),
    qat23=rid("MATCH (r:Race {year:2023, name:'Qatar Grand Prix'}) RETURN r.raceId AS id"),
    ita21=rid("MATCH (r:Race {year:2021, name:'Italian Grand Prix'}) RETURN r.raceId AS id"),
    mia24=rid("MATCH (r:Race {year:2024, name:'Miami Grand Prix'}) RETURN r.raceId AS id"),
    mon95=rid("MATCH (r:Race {year:1995, name:'Monaco Grand Prix'}) RETURN r.raceId AS id"),
)
P = lambda **kw: {k: kw.get(k) for k in ("driverId", "driver2Id", "constructorId", "circuitId",  # noqa: E731
                                          "raceId", "yearFrom", "yearTo", "beforeDate")}
CASES = {
    "driver_stats": P(driverId=IDS["ham"], yearFrom=2019, yearTo=2019),
    "driver_at_circuit": P(driverId=IDS["ham"], circuitId=IDS["sil"], yearTo=2019),
    "constructor_stats": P(constructorId=IDS["wil"], yearFrom=2014, yearTo=2021),
    "constructor_at_circuit": P(constructorId=IDS["mcl"], circuitId=IDS["monza"]),
    "h2h_finishes": P(driverId=IDS["ham"], driver2Id=IDS["bot"], constructorId=IDS["mer"]),
    "h2h_qualifying": P(driverId=IDS["nor"], driver2Id=IDS["ric"], constructorId=IDS["mcl"]),
    "race_podium": P(raceId=IDS["ger19"]),
    "driver_race_result": P(raceId=IDS["ger19"], driverId=IDS["ham"]),
    "circuit_info": P(circuitId=IDS["sil"]),
    "driver_qualifying": P(driverId=IDS["ver"], yearFrom=2023, yearTo=2023),
    "race_qualifying": P(raceId=IDS["ita21"]),
    "grid_gains": P(raceId=IDS["ita21"]),
    "grid_losses": P(raceId=IDS["ita21"]),
    "race_fastest_stops": P(raceId=IDS["qat23"]),
    "race_slowest_stops": P(raceId=IDS["qat23"]),
    "race_stops_per_driver": P(raceId=IDS["qat23"]),
    "driver_avg_stops": P(driverId=IDS["nor"], yearFrom=2023, yearTo=2023),
    "season_leaders": P(yearFrom=2021, yearTo=2021),
    "season_drivers": P(yearFrom=2022, yearTo=2022),
    "team_changes": P(yearFrom=2020, yearTo=2021),
    "season_calendar": P(yearFrom=2021, yearTo=2021),
    "race_fastest_lap": P(raceId=IDS["ita21"]),
    "driver_fastest_laps": P(driverId=IDS["ham"], yearFrom=2019, yearTo=2019),
    "circuit_lap_record": P(circuitId=IDS["sil"]),
    "circuit_fastest_lap_leaders": P(circuitId=IDS["monza"]),
    "pre_driver_at_circuit": P(driverId=IDS["nor"], circuitId=IDS["mon"], beforeDate="2024-05-05"),
    "pre_driver_form": P(driverId=IDS["nor"], beforeDate="2024-05-05"),
    "pre_constructor_reliability": P(constructorId=IDS["mcl"], beforeDate="2024-05-05"),
    "race_entry_team": P(raceId=IDS["mia24"], driverId=IDS["nor"]),
}
runs = []
for tid in TEMPLATES:
    r = R.run_template(tid, CASES[tid])
    runs.append(dict(template=tid, intent=TEMPLATES[tid].intent, params=r.params, rows=len(r.rows),
                     latency_ms=round(r.latency_ms, 1), first_row=r.rows[0] if r.rows else None))
    check(f"{tid:28s} {len(r.rows):2d} rows  {r.latency_ms:6.0f} ms", not r.empty, r.params)
    if SHOW and r.rows:
        print("        ", r.rows[0])
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "template_runs.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=runs[0].keys())
    w.writeheader()
    w.writerows(runs)

# ------------------------------------------------------------------ 3. cross-check with Milestone 2
print("\n== 3. Same numbers as the Milestone 2 verification queries (queries.txt)")
with open(os.path.join(HERE, "..", "queries.txt"), encoding="utf-8") as f:
    m2 = {int(n): q.strip() for n, q in re.findall(r"//(\d)\. Query \d\s*\n(.*?)(?=//\d\. Query|\Z)",
                                                    f.read(), re.S)}
q1 = {r["Driver"]: r for r in g.run(m2[1], {})[0]}
top = R.run_template("season_leaders", P(yearFrom=2021, yearTo=2021)).rows
check("season_leaders 2021 = M2 query 1 (points and wins of the top 5)",
      all(q1[r["Driver"]]["Points"] == r["Points"] and q1[r["Driver"]]["Wins"] == r["Wins"] for r in top),
      [(r, q1.get(r["Driver"])) for r in top])
q2 = {r["Constructor"]: r for r in g.run(m2[2], {})[0]}
cs = R.run_template("constructor_stats", CASES["constructor_stats"]).rows[0]
w2 = q2["Williams"]
check("constructor_stats Williams 2014-2021 = M2 query 2 (entries, classified, reliability)",
      (cs["Entries"], cs["Classified"]) == (w2["Entries"], w2["Classified"])
      and abs(cs["Reliability"] - w2["Reliability"]) < 0.001, (cs, w2))
q3 = {r["Constructor"]: r for r in g.run(m2[3], {})[0]}
h = R.run_template("h2h_finishes", CASES["h2h_finishes"]).rows[0]
check("h2h_finishes Hamilton-Bottas at Mercedes = M2 query 3",
      (h["Shared_Races"], h["Driver_1_Ahead"], h["Driver_2_Ahead"]) ==
      (q3["Mercedes"]["Shared_Races"], q3["Mercedes"]["Hamilton_Ahead"], q3["Mercedes"]["Bottas_Ahead"]),
      (h, q3.get("Mercedes")))
q4 = {r["Driver"]: r for r in g.run(m2[4], {})[0]}
a = R.run_template("driver_at_circuit", P(driverId=IDS["ham"], circuitId=IDS["mon"], yearTo=2019)).rows[0]
b = q4["Lewis Hamilton"]
check("driver_at_circuit Hamilton at Monaco before 2020 = M2 query 4",
      (a["Starts"], a["Wins"]) == (b["Starts"], b["Wins"]) and abs(a["Avg_Finish"] - b["Avg_Finish"]) < 0.01,
      (a, b))
q5 = g.run(m2[5], {})[0][0]
tc = R.run_template("team_changes", CASES["team_changes"]).rows
check("team_changes 2020->2021 = M2 query 5 (same drivers)",
      sorted(r["Driver"] for r in tc) == sorted(q5["Drivers"]), (len(tc), q5["Drivers_Changed"]))

# ------------------------------------------------------------------ 4. empty results
print("\n== 4. No data -> 'The knowledge graph has no data for that question.'")
for tid, params, why in [
    ("race_fastest_stops", P(raceId=IDS["mon95"]), "pit stops before 2011"),
    ("race_fastest_lap", P(raceId=IDS["mon95"]), "fastest laps before 2004"),
    ("driver_stats", P(driverId=IDS["nor"], yearFrom=2010, yearTo=2010), "driver not racing that year"),
    ("season_drivers", P(yearFrom=2030, yearTo=2030), "season outside the data"),
    ("h2h_finishes", P(driverId=IDS["ham"], driver2Id=IDS["nor"], constructorId=IDS["mcl"]),
     "never teammates"),
]:
    r = R.run_template(tid, params)
    check(f"{tid:22s} ({why})", r.empty and r.message == NO_DATA_MESSAGE and r.rows == [], r.rows)

# ------------------------------------------------------------------ 5. end-to-end
print("\n== 5. End-to-end: question -> intent + entities -> template -> rows")
from gazetteer import Gazetteer      # noqa: E402
from session import Session          # noqa: E402

s = Session(Gazetteer.load())
E2E = [  # (question, intent, status, expected template, check on first row)
    ("How many podiums did Leclerc get in 2022?", "driver_performance", OK, "driver_stats",
     lambda r: r[0]["Driver"] == "Charles Leclerc"),
    ("And in 2020?", "driver_performance", FOLLOWUP, "driver_stats",
     lambda r: r[0]["First_Season"] == 2020),
    ("How many wins did Lewis Hamilton have at Silverstone before 2020?", "driver_performance", OK,
     "driver_at_circuit", lambda r: r[0]["Last_Season"] <= 2019),
    ("How reliable was Williams between 2014 and 2021?", "constructor_performance", OK,
     "constructor_stats", lambda r: r[0]["Constructor"] == "Williams"),
    ("Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head", OK,
     "h2h_finishes", lambda r: r[0]["Races_As_Teammates"] > 0),
    ("Who won the 2019 German Grand Prix?", "race_circuit_facts", OK, "race_podium",
     lambda r: r[0]["Position"] == 1),
    ("Which driver gained the most places from the grid at Monza in 2021?", "qualifying_grid", OK,
     "grid_gains", lambda r: r[0]["Places_Gained"] >= r[-1]["Places_Gained"]),
    ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", "pit_stops", OK,
     "race_fastest_stops", lambda r: r[0]["Race"] == "Qatar Grand Prix"),
    ("Which drivers changed teams between 2020 and 2021?", "season_history", OK, "team_changes",
     lambda r: len(r) > 0),
    ("Who set the fastest lap at the 2021 Italian Grand Prix?", "fastest_laps", OK, "race_fastest_lap",
     lambda r: r[0]["Fastest_Lap_Rank"] == 1),
    ("How many poles did Verstappen take in 2023?", "qualifying_grid", OK, "driver_qualifying",
     lambda r: r[0]["Poles"] >= 0),
    ("Who scored the most points in 2016?", "season_history", OK, "season_leaders",
     lambda r: r[0]["Points"] >= r[-1]["Points"]),
]
for q, intent, st, want, ok in E2E:
    t = s.process(q, IntentResult(intent, st, "test"))
    if t.status != "ready":
        check(f"{q[:60]:60s} -> {want}", False, (t.status, t.message))
        continue
    r = R.retrieve(t.intent, {**t.params}, q)
    check(f"{q[:60]:60s} -> {r.template_id}", r.template_id == want and not r.empty and ok(r.rows),
          (r.template_id, r.params, r.rows[:2]))
    if SHOW:
        print("        ", r.rows[0])

g.close()
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
