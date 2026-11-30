import csv
import os
from datetime import datetime

from neo4j import GraphDatabase

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH = 2000


# ---------------------------------------------------------------- config
def read_config():
    for base in (HERE, os.getcwd()):
        path = os.path.join(base, "config.txt")
        if os.path.exists(path):
            break
    cfg = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            cfg[key.strip().upper()] = value.strip()
    return cfg


# ---------------------------------------------------------------- converters
def clean(v):
    if v is None:
        return None
    v = v.strip()
    return None if v in ("", "\\N") else v


def to_str(v):
    return clean(v)


def to_int(v):
    v = clean(v)
    return None if v is None else int(float(v))


def to_float(v):
    v = clean(v)
    return None if v is None else float(v)


def to_date(v):
    v = clean(v)
    if v is None:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(v, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"Unrecognised date: {v}")


# ---------------------------------------------------------------- loading
def load(filename, spec, fk_cols=()):
    """Return a list of {"p": properties (no missing values), "fk": foreign ids}."""
    rows = []
    path = os.path.join(HERE, filename)
    with open(path, newline="", encoding="utf-8-sig") as f:
        for rec in csv.DictReader(f):
            props = {}
            for col, prop, conv in spec:
                val = conv(rec.get(col))
                if val is not None:
                    props[prop] = val
            fk = {c: to_int(rec.get(c)) for c in fk_cols}
            rows.append({"p": props, "fk": fk})
    return rows


def run_batches(session, query, rows):
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        session.execute_write(lambda tx, c=chunk: tx.run(query, rows=c).consume())


# ---------------------------------------------------------------- main
def main():
    cfg = read_config()
    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    database = cfg.get("DATABASE") or None

    with driver, driver.session(database=database) as s:
        # ---- constraints (also give us indexes for fast MERGE / MATCH)
        for label, key in [
            ("Driver", "driverId"), ("Constructor", "constructorId"),
            ("Circuit", "circuitId"), ("Season", "year"),
            ("Status", "statusId"), ("Race", "raceId"),
            ("Result", "resultId"), ("Qualifying", "qualifyId"),
            ("PitStop", "eventId"),
        ]:
            s.run(f"CREATE CONSTRAINT {label.lower()}_{key}_unique IF NOT EXISTS "
                  f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE").consume()

        # ---- 1. entity nodes
        entities = [
            ("drivers.csv", "Driver", "driverId", [
                ("driverId", "driverId", to_int), ("driverRef", "driverRef", to_str),
                ("number", "number", to_int), ("code", "code", to_str),
                ("forename", "forename", to_str), ("surname", "surname", to_str),
                ("dob", "dob", to_date), ("nationality", "nationality", to_str)]),
            ("constructors.csv", "Constructor", "constructorId", [
                ("constructorId", "constructorId", to_int),
                ("constructorRef", "constructorRef", to_str),
                ("name", "constructor_name", to_str),
                ("nationality", "constructor_nationality", to_str)]),
            ("circuits.csv", "Circuit", "circuitId", [
                ("circuitId", "circuitId", to_int), ("circuitRef", "circuitRef", to_str),
                ("name", "circuit_name", to_str), ("location", "circuit_loc", to_str),
                ("country", "circuit_country", to_str), ("lat", "lat", to_float),
                ("lng", "lng", to_float), ("alt", "alt", to_int)]),
            ("seasons.csv", "Season", "year", [("year", "year", to_int)]),
            ("status.csv", "Status", "statusId", [
                ("statusId", "statusId", to_int), ("status", "status", to_str)]),
        ]
        for fname, label, key, spec in entities:
            rows = load(fname, spec)
            run_batches(s, f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.p.{key}}}) "
                           f"SET n += row.p", rows)
            print(f"{label}: {len(rows)}")

        # ---- 2. Race + its relationships
        races = load("races.csv", [
            ("raceId", "raceId", to_int), ("year", "year", to_int),
            ("round", "round", to_int), ("name", "name", to_str),
            ("date", "date", to_date), ("time", "time", to_str)], fk_cols=["circuitId"])
        run_batches(s, """
            UNWIND $rows AS row
            MERGE (r:Race {raceId: row.p.raceId})
            SET r += row.p
            WITH r, row
            MATCH (c:Circuit {circuitId: row.fk.circuitId})
            MATCH (se:Season {year: row.p.year})
            MERGE (r)-[:AT_CIRCUIT]->(c)
            MERGE (r)-[:IN_SEASON]->(se)
        """, races)
        print(f"Race: {len(races)}")

        # ---- 3. fact nodes
        results = load("results.csv", [
            ("resultId", "resultId", to_int), ("number", "number", to_int),
            ("grid", "grid", to_int), ("position", "position", to_int),
            ("positionText", "positionText", to_str),
            ("positionOrder", "positionOrder", to_int), ("points", "points", to_float),
            ("laps", "laps", to_int), ("time", "time", to_str),
            ("milliseconds", "milliseconds", to_int), ("fastestLap", "fastestLap", to_int),
            ("rank", "rank", to_int), ("fastestLapTime", "fastestLapTime", to_str),
            ("fastestLapSpeed", "fastestLapSpeed", to_float)],
            fk_cols=["raceId", "driverId", "constructorId", "statusId"])
        run_batches(s, """
            UNWIND $rows AS row
            MERGE (f:Result {resultId: row.p.resultId})
            SET f += row.p
            WITH f, row
            MATCH (r:Race {raceId: row.fk.raceId})
            MATCH (d:Driver {driverId: row.fk.driverId})
            MATCH (c:Constructor {constructorId: row.fk.constructorId})
            MATCH (st:Status {statusId: row.fk.statusId})
            MERGE (f)-[:FOR_RACE]->(r)
            MERGE (f)-[:BY_DRIVER]->(d)
            MERGE (f)-[:FOR_CONSTRUCTOR]->(c)
            MERGE (f)-[:HAS_STATUS]->(st)
        """, results)
        print(f"Result: {len(results)}")

        quali = load("qualifying.csv", [
            ("qualifyId", "qualifyId", to_int), ("number", "number", to_int),
            ("position", "position", to_int), ("q1", "q1", to_str),
            ("q2", "q2", to_str), ("q3", "q3", to_str)],
            fk_cols=["raceId", "driverId", "constructorId"])
        run_batches(s, """
            UNWIND $rows AS row
            MERGE (f:Qualifying {qualifyId: row.p.qualifyId})
            SET f += row.p
            WITH f, row
            MATCH (r:Race {raceId: row.fk.raceId})
            MATCH (d:Driver {driverId: row.fk.driverId})
            MATCH (c:Constructor {constructorId: row.fk.constructorId})
            MERGE (f)-[:FOR_RACE]->(r)
            MERGE (f)-[:BY_DRIVER]->(d)
            MERGE (f)-[:FOR_CONSTRUCTOR]->(c)
        """, quali)
        print(f"Qualifying: {len(quali)}")

        pits = load("pit_stops.csv", [
            ("stop", "stop", to_int), ("lap", "lap", to_int),
            ("time", "time", to_str), ("duration", "duration", to_str),
            ("milliseconds", "milliseconds", to_int)],
            fk_cols=["raceId", "driverId"])
        for row in pits:
            fk = row["fk"]
            row["p"]["eventId"] = f"{fk['raceId']}:{fk['driverId']}:{row['p']['stop']}"
        run_batches(s, """
            UNWIND $rows AS row
            MERGE (f:PitStop {eventId: row.p.eventId})
            SET f += row.p
            WITH f, row
            MATCH (r:Race {raceId: row.fk.raceId})
            MATCH (d:Driver {driverId: row.fk.driverId})
            MERGE (f)-[:FOR_RACE]->(r)
            MERGE (f)-[:BY_DRIVER]->(d)
        """, pits)
        print(f"PitStop: {len(pits)}")

        # ---- 4. sanity check
        n = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        r = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        print(f"TOTAL nodes={n} (expected 51113), relationships={r} (expected 163510)")


if __name__ == "__main__":
    main()
