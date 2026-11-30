"""Build data/gazetteer.json (every recognisable name) from the knowledge graph.

Usage (from the project root):
    .venv/Scripts/python app/build_gazetteer.py                 # from Neo4j (config.txt)
    .venv/Scripts/python app/build_gazetteer.py --csv DATA_DIR  # from the Kaggle CSVs

Neo4j is the default because the assistant's answers come from the graph, so names
must match it exactly. It only READS the graph: the Milestone 2 schema is unchanged.
config.txt uses the Milestone 2 format: URI=, USERNAME=, PASSWORD= (optional DATABASE=).
"""
import argparse
import csv
import json
import os
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "data", "gazetteer.json")

# Every query ends with an aggregation or returns a bounded entity list.
Q_DRIVERS = """
MATCH (d:Driver)
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)
RETURN d.driverId AS id, d.driverRef AS ref, d.forename AS forename, d.surname AS surname,
       d.code AS code, d.nationality AS nationality,
       min(r.year) AS first_year, max(r.year) AS last_year, count(DISTINCT r) AS entries
"""
Q_CONSTRUCTORS = """
MATCH (c:Constructor)
OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
RETURN c.constructorId AS id, c.constructorRef AS ref, c.constructor_name AS name,
       min(r.year) AS first_year, max(r.year) AS last_year, count(DISTINCT r) AS entries
"""
Q_CIRCUITS = """
MATCH (c:Circuit)
RETURN c.circuitId AS id, c.circuitRef AS ref, c.circuit_name AS name,
       c.circuit_loc AS location, c.circuit_country AS country
"""
Q_RACES = """
MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
RETURN r.raceId AS id, r.year AS year, r.round AS round, r.name AS name,
       toString(r.date) AS date, c.circuitId AS circuit_id
"""


def read_config():
    for base in (ROOT, os.getcwd()):
        path = os.path.join(base, "config.txt")
        if os.path.exists(path):
            cfg = {}
            with open(path, encoding="utf-8-sig") as f:
                for line in f:
                    if "=" in line and not line.strip().startswith("#"):
                        k, v = line.split("=", 1)
                        cfg[k.strip().upper()] = v.strip()
            return cfg
    raise FileNotFoundError("config.txt not found (URI=, USERNAME=, PASSWORD=)")


def from_neo4j():
    from neo4j import GraphDatabase
    cfg = read_config()
    drv = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    with drv, drv.session(database=cfg.get("DATABASE") or None) as s:
        get = lambda q: [dict(r) for r in s.run(q)]      # noqa: E731
        return dict(drivers=get(Q_DRIVERS), constructors=get(Q_CONSTRUCTORS),
                    circuits=get(Q_CIRCUITS), races=get(Q_RACES)), "neo4j"


def from_csv(data_dir):
    def rows(name):
        with open(os.path.join(data_dir, f"{name}.csv"), newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def num(v):
        return None if v in ("", "\\N", None) else int(float(v))

    races = [dict(id=num(r["raceId"]), year=num(r["year"]), round=num(r["round"]), name=r["name"],
                  date=r["date"], circuit_id=num(r["circuitId"])) for r in rows("races")]
    year_of = {r["id"]: r["year"] for r in races}
    d_years, c_years, d_races, c_races = {}, {}, {}, {}
    for r in rows("results"):
        y = year_of.get(num(r["raceId"]))
        for key, store, races in ((num(r["driverId"]), d_years, d_races),
                                  (num(r["constructorId"]), c_years, c_races)):
            lo, hi = store.get(key, (y, y))
            store[key] = (min(lo, y), max(hi, y))
            races.setdefault(key, set()).add(num(r["raceId"]))
    drivers = [dict(id=num(d["driverId"]), ref=d["driverRef"], forename=d["forename"],
                    surname=d["surname"], code=None if d["code"] == "\\N" else d["code"],
                    nationality=d["nationality"],
                    first_year=d_years.get(num(d["driverId"]), (None, None))[0],
                    last_year=d_years.get(num(d["driverId"]), (None, None))[1],
                    entries=len(d_races.get(num(d["driverId"]), ())))
               for d in rows("drivers")]
    constructors = [dict(id=num(c["constructorId"]), ref=c["constructorRef"], name=c["name"],
                         first_year=c_years.get(num(c["constructorId"]), (None, None))[0],
                         last_year=c_years.get(num(c["constructorId"]), (None, None))[1],
                         entries=len(c_races.get(num(c["constructorId"]), ())))
                    for c in rows("constructors")]
    circuits = [dict(id=num(c["circuitId"]), ref=c["circuitRef"], name=c["name"],
                     location=c["location"], country=c["country"]) for c in rows("circuits")]
    return dict(drivers=drivers, constructors=constructors, circuits=circuits, races=races), "csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="folder with the Kaggle CSVs (instead of Neo4j)")
    args = ap.parse_args()
    data, source = from_csv(args.csv) if args.csv else from_neo4j()
    years = [r["year"] for r in data["races"]]
    data["meta"] = dict(source=source, built=datetime.now().isoformat(timespec="seconds"),
                        min_year=min(years), max_year=max(years))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"Wrote {OUT}: {len(data['drivers'])} drivers, {len(data['constructors'])} constructors, "
          f"{len(data['circuits'])} circuits, {len(data['races'])} races "
          f"({min(years)}-{max(years)}) from {source}")


if __name__ == "__main__":
    main()
