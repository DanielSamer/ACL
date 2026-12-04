"""Neo4j access for the retrieval layer (READ-ONLY: the Milestone 2 schema is never changed).

Credentials come from config.txt in the Milestone 2 format (URI=, USERNAME=, PASSWORD=,
optional DATABASE=). config.txt is git-ignored.
"""
import os
import time
from datetime import date, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")


def read_config() -> dict:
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


def _plain(v):
    """Neo4j values -> plain Python (dates as ISO strings) so rows can be shown / sent to the LLM."""
    if isinstance(v, float):
        return round(v, 3)
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if hasattr(v, "iso_format"):                     # neo4j.time.Date / DateTime
        return v.iso_format()
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    return v


class Graph:
    def __init__(self, cfg: dict | None = None):
        from neo4j import GraphDatabase
        cfg = cfg or read_config()
        self.driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
        self.database = cfg.get("DATABASE") or None

    def run(self, cypher: str, params: dict) -> tuple[list[dict], list[str], float]:
        """Run a READ query with parameters. Returns (rows, columns, latency_ms)."""
        t0 = time.perf_counter()
        with self.driver.session(database=self.database, default_access_mode="READ") as s:
            result = s.run(cypher, params)
            columns = list(result.keys())
            rows = [{k: _plain(rec[k]) for k in columns} for rec in result]
        return rows, columns, (time.perf_counter() - t0) * 1000

    def close(self):
        self.driver.close()
