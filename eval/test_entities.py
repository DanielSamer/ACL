"""Step 3 tests: entity extraction, entity cache, follow-ups, clarifications.

Run:  .venv/Scripts/python eval/test_entities.py           (fixed intents, fast)
      .venv/Scripts/python eval/test_entities.py --live    (+ real embedding classifier)

Part 1 passes the intent in by hand, so a classifier mistake cannot hide an entity bug.
Uses data/gazetteer.json if it exists (built from Neo4j), else eval/fixture_gazetteer.json.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))

from gazetteer import FIXTURE_PATH, Gazetteer           # noqa: E402
from intent_common import FOLLOWUP, OK, OUT_OF_SCOPE, IntentResult  # noqa: E402
from session import Session                             # noqa: E402

G = Gazetteer.load(FIXTURE_PATH)       # tests use fixed ids from the fixture
results = []


def I(label, status=OK):
    return IntentResult(label, status, "test")


def check(name, cond, detail=""):
    cond = bool(cond)
    results.append(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + ("" if cond else f"   <-- {detail}"))


def val(turn, slot):
    e = turn.entities.get(slot)
    return e["value"] if e else None


def src(turn, slot):
    e = turn.entities.get(slot)
    return e["source"] if e else None


def scenario(title):
    print(f"\n== {title}")
    return Session(G)


# --------------------------------------------------------------------------------------
s = scenario("PDF follow-up chain (driver)")
t = s.process("How many podiums did Leclerc get in 2022?", I("driver_performance"))
check("Leclerc + 2022", val(t, "driver") == 844 and val(t, "season") == 2022, t.entities)
t = s.process("And in 2020?", I("driver_performance", FOLLOWUP))
check("'And in 2020?' keeps driver, replaces season",
      val(t, "driver") == 844 and src(t, "driver") == "cache" and val(t, "season") == 2020, t.entities)
t = s.process("What about Norris?", I("driver_performance", FOLLOWUP))
check("'What about Norris?' keeps season, replaces driver",
      val(t, "driver") == 846 and val(t, "season") == 2020 and src(t, "season") == "cache", t.entities)
t = s.process("2021?", I("driver_performance", FOLLOWUP))
check("'2021?' reuses cached driver", val(t, "driver") == 846 and val(t, "season") == 2021, t.entities)
t = s.process("How many points did he score in 2019?", I("driver_performance"))
check("'he' reuses cached driver", val(t, "driver") == 846 and val(t, "season") == 2019, t.entities)
before = dict(s.cache)
t = s.process("Who won the 2022 football World Cup?", I("out_of_scope", OUT_OF_SCOPE))
check("out-of-domain question -> refusal", t.status == "out_of_scope", t.status)
check("out-of-domain question does not clear the cache", s.cache == before, (before, s.cache))
t = s.process("And in 2018?", I("driver_performance", FOLLOWUP))
check("cache still works after the refusal", val(t, "driver") == 846 and val(t, "season") == 2018,
      t.entities)
check("cache is visible for the UI", t.cache.get("driver", "").startswith("Lando Norris")
      and t.cache.get("season") == "2018", t.cache)

s = scenario("Constructor aliases, ranges, season replaces range")
t = s.process("How reliable was Williams between 2014 and 2021?", I("constructor_performance"))
check("Williams 2014-2021", val(t, "constructor") == 3 and val(t, "year_from") == 2014
      and val(t, "year_to") == 2021, t.entities)
t = s.process("And in 2020?", I("constructor_performance", FOLLOWUP))
check("season replaces the range", val(t, "season") == 2020 and val(t, "year_from") is None
      and val(t, "constructor") == 3, t.entities)
t = s.process("How many points did redbull score in 2021?", I("constructor_performance"))
check("'redbull' -> Red Bull", val(t, "constructor") == 9, t.entities)
t = s.process("mercedes amg points in 2019", I("constructor_performance"))
check("'mercedes amg' -> Mercedes", val(t, "constructor") == 131, t.entities)
t = s.process("Lotus wins in the 1970s", I("constructor_performance"))
check("'Lotus' + 1970s -> Team Lotus (only one active)", val(t, "constructor") == 32
      and val(t, "year_from") == 1970 and val(t, "year_to") == 1979, t.entities)
t = s.process("How many wins did Haas get since 2016?", I("constructor_performance"))
check("'since 2016' -> year_from only", val(t, "year_from") == 2016 and val(t, "year_to") is None
      and val(t, "constructor") == 210, t.entities)

s = scenario("Ambiguous driver names")
t = s.process("How many wins did Schumacher get?", I("driver_performance"))
check("'Schumacher' with no year -> ask", t.status == "clarify" and "Mick" in t.message
      and "Ralf" in t.message, t.message)
t = s.process("Michael", I("driver_performance", FOLLOWUP))
check("reply 'Michael' resolves it", t.status == "ready" and val(t, "driver") == 30, t.entities)
t = s.process("How many wins did Schumacher get in 2021?", I("driver_performance"))
check("'Schumacher' + 2021 -> Mick without asking", val(t, "driver") == 854, (t.status, t.message))
t = s.process("How many wins did Schumacher get in 2004?", I("driver_performance"))
check("'Schumacher' + 2004 -> still 2 options, ask", t.status == "clarify"
      and "Mick" not in t.message, t.message)
t = s.process("2", I("driver_performance", FOLLOWUP))
check("reply '2' picks option 2 (Michael)", val(t, "driver") == 30, t.entities)
t = s.process("How did Hill do in 1962?", I("driver_performance"))
check("'Hill' in 1962 -> Graham or Phil, ask", t.status == "clarify" and "Damon" not in t.message,
      t.message)
t = s.process("How many wins did Lewis get in 2019?", I("driver_performance"))
check("'Lewis' + 2019 -> Hamilton (Jackie Lewis inactive)", val(t, "driver") == 1, t.entities)

s = scenario("Missing entities -> ask, then continue")
t = s.process("How many podiums in 2022?", I("driver_performance"))
check("no driver and empty cache -> ask", t.status == "clarify" and "driver" in t.message.lower(),
      t.message)
t = s.process("Hamilton", I("driver_performance", FOLLOWUP))
check("reply fills the driver, keeps 2022", val(t, "driver") == 1 and val(t, "season") == 2022,
      t.entities)
t = s.process("How many podiums did Bottas get in 2019?", I("driver_performance"))
t = s.process("How many poles in 2019?", I("qualifying_grid"))
check("missing required driver taken from cache (no question)", val(t, "driver") == 822
      and src(t, "driver") == "cache", (t.status, t.message, t.entities))
t = s.process("Predict Leclerc", I("podium_prediction"))
check("prediction without a race -> ask for the race", t.status == "clarify"
      and "race" in t.message.lower(), t.message)
t = s.process("What is the capital of France?", I("out_of_scope", OUT_OF_SCOPE))
check("a new unrelated message drops the pending question", s.pending is None
      and t.status == "out_of_scope", t.status)

s = scenario("Head-to-head")
t = s.process("Who finished ahead more often, Norris or Ricciardo at McLaren?", I("head_to_head"))
check("two drivers + team", val(t, "driver") == 846 and val(t, "driver2") == 817
      and val(t, "constructor") == 1, t.entities)
t = s.process("Compare Hamilton, Russell and Bottas in 2022", I("head_to_head"))
check("three drivers -> ask which two (Option A)", t.status == "clarify" and "two" in t.message,
      t.message)
t = s.process("Hamilton and Russell", I("head_to_head", FOLLOWUP))
check("reply picks the two", val(t, "driver") == 1 and val(t, "driver2") == 847
      and val(t, "season") == 2022, t.entities)
t = s.process("What about Bottas?", I("head_to_head", FOLLOWUP))
check("follow-up replaces the first driver, keeps the second",
      val(t, "driver") == 822 and val(t, "driver2") == 847, t.entities)
s2 = Session(G)
t = s2.process("Compare Norris with his teammate", I("head_to_head"))
check("one driver -> ask for the second", t.status == "clarify" and "Norris" in t.message, t.message)
t = s2.process("Piastri", I("head_to_head", FOLLOWUP))
check("reply adds the second driver", val(t, "driver") == 846 and val(t, "driver2") == 857,
      t.entities)

s = scenario("Races: Grand Prix + year, circuit + year, renamed, two races")
t = s.process("Who won the 2019 German GP?", I("race_circuit_facts"))
check("'2019 German GP' -> race", val(t, "race") == 1001 and val(t, "circuit") == 10, t.entities)
t = s.process("And in 2020?", I("race_circuit_facts", FOLLOWUP))
check("same GP in a year with no such race -> ask", t.status == "clarify"
      and "German Grand Prix" in t.message, t.message)
t = s.process("Who won at Silverstone in 2020?", I("race_circuit_facts"))
check("two races at Silverstone in 2020 -> ask", t.status == "clarify"
      and "70th Anniversary" in t.message, t.message)
t = s.process("the 70th Anniversary one", I("race_circuit_facts", FOLLOWUP))
check("reply picks the race", val(t, "race") == 1004, t.entities)
t = s.process("Brazilian GP 2021 results", I("race_circuit_facts"))
check("'Brazilian GP 2021' -> the renamed 2021 Sao Paulo GP", val(t, "race") == 1009,
      (t.entities, t.notes))
t = s.process("Who won at Las Vegas in 2023?", I("race_circuit_facts"))
check("'Las Vegas' + 2023 -> the Strip circuit, not Caesars Palace", val(t, "circuit") == 80
      and val(t, "race") == 1015, (t.status, t.message, t.entities))
t = s.process("What was the fastest pit stop at the 2023 Qatar Grand Prix?", I("pit_stops"))
check("pit stops: 2023 Qatar GP", val(t, "race") == 1006, t.entities)
t = s.process("How about at Monaco?", I("pit_stops", FOLLOWUP))
check("follow-up changes circuit -> race at Monaco in the cached year", val(t, "race") == 1013,
      (t.status, t.message, t.entities))

s = scenario("A new question does not inherit unrelated slots")
t = s.process("How many wins did Hamilton have at Silverstone before 2020?", I("driver_performance"))
check("Hamilton, Silverstone, up to 2019", val(t, "driver") == 1 and val(t, "circuit") == 9
      and val(t, "year_to") == 2019, t.entities)
t = s.process("Who won the 2019 German Grand Prix?", I("race_circuit_facts"))
check("new intent: no cached driver leaks in", "driver" not in t.entities, t.entities)
t = s.process("How many wins did Hamilton have in Monte Carlo since 2010?", I("driver_performance"))
check("city 'Monte Carlo' -> Circuit de Monaco", val(t, "circuit") == 6, t.entities)

s = scenario("Prediction entities (pre-fill the form)")
t = s.process("Predict Norris at the 2024 Miami Grand Prix starting P3", I("podium_prediction"))
check("driver + race + grid", val(t, "driver") == 846 and val(t, "race") == 1007
      and val(t, "grid") == 3, t.entities)
t = s.process("Hamilton qualified 5th for Silverstone 2021, podium chances?", I("podium_prediction"))
check("circuit + year -> race; qualified 5th", val(t, "race") == 1019 and val(t, "quali_pos") == 5,
      t.entities)
t = s.process("If Leclerc qualifies on pole at Monaco 2023, can he get a podium?",
              I("podium_prediction"))
check("'qualifies on pole' -> quali_pos 1", val(t, "quali_pos") == 1 and val(t, "race") == 1013,
      t.entities)
check("Cypher params ready for Step 4", t.params.get("raceId") == 1013
      and t.params.get("driverId") == 844, t.params)

s = scenario("Out-of-range year")
t = s.process("How many podiums did Hamilton get in 2030?", I("driver_performance"))
check("ready, with a note that the graph ends in 2024", t.status == "ready"
      and any("2030" in n for n in t.notes), t.notes)

# --------------------------------------------------------------------------------------
if "--real" in sys.argv:
    # Same behaviours, checked BY NAME against data/gazetteer.json built from Neo4j.
    R = Gazetteer.load()
    print(f"\n== Real gazetteer: {R.path}\n   {len(R.drivers)} drivers, {len(R.constructors)} "
          f"constructors, {len(R.circuits)} circuits, {len(R.races)} races")

    def lab(turn, slot):
        e = turn.entities.get(slot)
        return e["label"] if e else ""

    s = Session(R)
    t = s.process("How many podiums did Leclerc get in 2022?", I("driver_performance"))
    check("real: Leclerc", lab(t, "driver").startswith("Charles Leclerc"), t.entities)
    t = s.process("What about Norris?", I("driver_performance", FOLLOWUP))
    check("real: follow-up Norris keeps 2022", lab(t, "driver").startswith("Lando Norris")
          and val(t, "season") == 2022, t.entities)
    t = s.process("How many wins did Schumacher get?", I("driver_performance"))
    check("real: 'Schumacher' -> ask", t.status == "clarify" and "Michael" in t.message
          and "Mick" in t.message, t.message)
    print("        ", t.message)
    t = s.process("Michael", I("driver_performance", FOLLOWUP))
    check("real: reply 'Michael'", lab(t, "driver").startswith("Michael Schumacher"), t.entities)
    t = s.process("How many wins did Schumacher get in 2021?", I("driver_performance"))
    check("real: Schumacher + 2021 -> Mick", lab(t, "driver").startswith("Mick Schumacher"),
          (t.status, t.message))
    t = s.process("How many wins did Hamilton have at Silverstone before 2020?", I("driver_performance"))
    check("real: 'Hamilton' before 2020 -> always ask (Lewis or Duncan)", t.status == "clarify"
          and "Lewis Hamilton" in t.message and "Duncan Hamilton" in t.message, t.message)
    print("        ", t.message)
    t = s.process("Lewis", I("driver_performance", FOLLOWUP))
    check("real: reply 'Lewis' -> Lewis Hamilton, Silverstone, up to 2019",
          lab(t, "driver").startswith("Lewis Hamilton") and "Silverstone" in lab(t, "circuit")
          and val(t, "year_to") == 2019, t.entities)
    t = s.process("And in 2021?", I("driver_performance", FOLLOWUP))
    check("real: follow-up reuses the confirmed driver, no new question",
          t.status == "ready" and lab(t, "driver").startswith("Lewis Hamilton"), (t.status, t.message))
    t = s.process("How many wins did Lewis Hamilton get in 2008?", I("driver_performance"))
    check("real: full name -> no question", lab(t, "driver").startswith("Lewis Hamilton"),
          (t.status, t.message))
    t = s.process("How many wins did Verstappen get?", I("driver_performance"))
    check("real: 'Verstappen' (Max 209 vs Jos 107) -> still asks", t.status == "clarify"
          and "Jos" in t.message, t.message)
    t = s.process("How many wins did Verstappen get in 2022?", I("driver_performance"))
    check("real: 'Verstappen' + 2022 -> Max", lab(t, "driver").startswith("Max Verstappen"),
          (t.status, t.message))
    t = s.process("How reliable was Williams between 2014 and 2021?", I("constructor_performance"))
    check("real: Williams", lab(t, "constructor").startswith("Williams"), (t.status, t.message))
    for alias, name in [("redbull", "Red Bull"), ("mercedes amg", "Mercedes"), ("Haas", "Haas"),
                        ("Alpine", "Alpine"), ("Aston Martin", "Aston Martin")]:
        t = s.process(f"How many points did {alias} score in 2022?", I("constructor_performance"))
        check(f"real: team '{alias}'", lab(t, "constructor").startswith(name), (t.status, t.message))
    for alias, name in [("Silverstone", "Silverstone"), ("Monza", "Monza"),
                        ("Monte Carlo", "Monaco"), ("Spa", "Spa"), ("Interlagos", "Carlos Pace"),
                        ("Abu Dhabi", "Yas Marina"), ("Austin", "Americas"),
                        ("Montreal", "Gilles Villeneuve"), ("Budapest", "Hungaroring")]:
        t = s.process(f"How many wins did Lewis Hamilton have at {alias} before 2020?",
                      I("driver_performance"))
        check(f"real: circuit '{alias}'", name in lab(t, "circuit"), (t.status, t.message, t.entities))
    for q, race in [("Who won the 2019 German Grand Prix?", "2019 German Grand Prix"),
                    ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", "2023 Qatar Grand Prix"),
                    ("Who won the Brazilian GP in 2021?", "2021 São Paulo Grand Prix"),
                    ("Which driver gained the most places from the grid at Monza in 2021?",
                     "2021 Italian Grand Prix")]:
        t = s.process(q, I("race_circuit_facts"))
        check(f"real: race '{race}'", lab(t, "race") == race, (t.status, t.message, t.entities))
    t = s.process("Who won at Silverstone in 2020?", I("race_circuit_facts"))
    check("real: 2 races at Silverstone 2020 -> ask", t.status == "clarify"
          and "70th Anniversary" in t.message, t.message)
    t = s.process("Predict Norris at the 2024 Miami Grand Prix starting P3", I("podium_prediction"))
    check("real: prediction entities", lab(t, "race") == "2024 Miami Grand Prix"
          and val(t, "grid") == 3 and lab(t, "driver").startswith("Lando Norris"), t.entities)
    t = s.process("Who finished ahead more often, Norris or Ricciardo at McLaren?", I("head_to_head"))
    check("real: head-to-head", lab(t, "driver").startswith("Lando Norris")
          and lab(t, "driver2").startswith("Daniel Ricciardo")
          and lab(t, "constructor").startswith("McLaren"), (t.status, t.message, t.entities))
    # ---- bugs found in the Section 1 re-audit (A, B, C)
    s = Session(R)
    t = s.process("How did Hamilton do in 2025?", I("driver_performance"))
    t = s.process("How many wins did Lewis Hamilton get between 2014 and 2020?", I("driver_performance"))
    check("real A: a full new question is not swallowed by a pending 'which one?'",
          val(t, "year_from") == 2014 and val(t, "year_to") == 2020 and val(t, "season") is None,
          t.entities)
    t = s.process("And Rosberg?", I("driver_performance", FOLLOWUP))
    check("real A: follow-up uses the cached range -> Nico Rosberg",
          lab(t, "driver").startswith("Nico Rosberg"), (t.status, t.message))
    t = s.process("Pit stops at the 1995 Monaco GP", I("pit_stops"))
    t = s.process("Who won in 2021?", I("race_circuit_facts"))
    check("real B: a cached 1995 race/circuit is not reused for a 2021 question -> ask",
          t.status == "clarify" and "race" in t.message.lower(), (t.status, t.message, t.entities))
    t = s.process("Who won in Mexico in 2021?", I("race_circuit_facts"))
    check("real C: country 'Mexico' + 2021 -> 2021 Mexico City GP",
          lab(t, "race") == "2021 Mexico City Grand Prix", (t.status, t.message, t.entities))
    t = s.process("Who won in Italy in 2021?", I("race_circuit_facts"))
    check("real C: 'Italy' 2021 (Monza and Imola) -> ask", t.status == "clarify"
          and "Monza" in t.message and "Ferrari" in t.message, t.message)
    t = s.process("How many points did Ferrari score in 2022?", I("constructor_performance"))
    check("real: 'Ferrari' is the team, not the Imola circuit", lab(t, "constructor").startswith("Ferrari")
          and "circuit" not in t.entities, t.entities)
    G = R            # the --live conversation below then uses the real names too

if "--live" in sys.argv:
    from intent_classifier import load_classifier
    print("\n== Live conversation with the deployed embedding classifier")
    s = Session(G, classifier=load_classifier())
    for msg in ["How many podiums did Leclerc get in 2022?", "And in 2020?", "What about Norris?",
                "Who won the 2022 football World Cup?", "2021?",
                "How many wins did Schumacher get?", "Michael",
                "Predict Norris at the 2024 Miami Grand Prix"]:
        t = s.process(msg)
        ents = {k: f'{v["label"]} [{v["source"]}]' for k, v in t.entities.items()}
        print(f"  > {msg}\n    {t.status} | intent={t.intent} ({t.intent_status}) | "
              f"{t.message or ents}\n    cache={t.cache}")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
