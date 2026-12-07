"""Step 7 - subgraph for graphical results (PDF Section 5, chat view, item 3).

A 'graphical' template returns graph facts: entities (Driver, Race, ...) joined through
Result / Qualifying / PitStop nodes. For those, the trace shows the SUBGRAPH behind the rows:
a drawing, a node table, an edge table and relationship statements such as
(Result)-[:BY_DRIVER]->(Driver).

The subgraph is built from the returned rows with one spec per template: which columns are
which nodes, and which Milestone 2 relationships join them (same directions as the Cypher):
    (Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)-[:AT_CIRCUIT]->(Circuit)
    (Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver)
    (Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)
    (Result)-[:HAS_STATUS]->(Status),  (Race)-[:IN_SEASON]->(Season)
Nodes with the same label and name are merged (one Race node for a podium of three).
Aggregated templates (e.g. season points leaders) get one node standing for the set of
Result nodes behind the count, named 'n results'.
"""
from dataclasses import dataclass


def _race(r):
    return f"{r['Season']} {r['Race']}" if r.get("Season") is not None else str(r["Race"])


def _seasons(r):
    a, b = r.get("First_Season"), r.get("Last_Season")
    return str(a) if a == b else f"{a}–{b}"


# alias -> (Label, name(row), [property columns], one node per row?)
def N(label, name, props=(), per_row=False):
    return (label, name, list(props), per_row)


RACE = N("Race", _race)
DRIVER = N("Driver", lambda r: r["Driver"])
CONSTRUCTOR = N("Constructor", lambda r: r["Constructor"])
CIRCUIT = N("Circuit", lambda r: r["Circuit"])

SPECS = {
    "race_podium": {
        "nodes": {"F": N("Result", lambda r: f"P{r['Position']}", ["Position", "Points"], True),
                  "Race": RACE, "Driver": DRIVER, "Constructor": CONSTRUCTOR, "Circuit": CIRCUIT},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver"),
                  ("F", "FOR_CONSTRUCTOR", "Constructor"), ("Race", "AT_CIRCUIT", "Circuit")]},
    "driver_race_result": {
        "nodes": {"F": N("Result", lambda r: f"{r['Position_Text']} (grid {r['Grid']})",
                         ["Grid", "Position_Text", "Points", "Laps"], True),
                  "Race": RACE, "Driver": DRIVER, "Constructor": CONSTRUCTOR,
                  "Status": N("Status", lambda r: r["Status"])},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver"),
                  ("F", "FOR_CONSTRUCTOR", "Constructor"), ("F", "HAS_STATUS", "Status")]},
    "race_qualifying": {
        "nodes": {"F": N("Qualifying", lambda r: f"Q P{r['Qualifying_Position']}",
                         ["Qualifying_Position", "Q1", "Q2", "Q3"], True),
                  "Race": RACE, "Driver": DRIVER, "Constructor": CONSTRUCTOR},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver"),
                  ("F", "FOR_CONSTRUCTOR", "Constructor")]},
    "grid_gains": {
        "nodes": {"F": N("Result", lambda r: f"grid {r['Grid']} → P{r['Finish']}",
                         ["Grid", "Finish", "Places_Gained"], True),
                  "Race": RACE, "Driver": DRIVER},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver")]},
    "race_fastest_stops": {
        "nodes": {"F": N("PitStop", lambda r: f"stop {r['Stop']}, lap {r['Lap']}: {r['Duration']}s",
                         ["Stop", "Lap", "Duration"], True),
                  "Race": RACE, "Driver": DRIVER},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver")]},
    "race_stops_per_driver": {
        "nodes": {"F": N("PitStop", lambda r: f"{r['Stops']} stops",
                         ["Stops", "Stop_Laps", "Fastest_Stop_s"], True),
                  "Race": RACE, "Driver": DRIVER},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver")]},
    "season_leaders": {
        "nodes": {"F": N("Result", lambda r: f"results: {r['Points']} pts, {r['Wins']} wins",
                         ["Points", "Wins"], True),
                  "Driver": DRIVER,
                  "Race": N("Race", lambda r: f"races of {_seasons(r)}"),
                  "Season": N("Season", _seasons)},
        "edges": [("F", "BY_DRIVER", "Driver"), ("F", "FOR_RACE", "Race"),
                  ("Race", "IN_SEASON", "Season")]},
    "team_changes": {
        "nodes": {"F1": N("Result", lambda r: f"{r['Driver']}: earlier season", (), True),
                  "F2": N("Result", lambda r: f"{r['Driver']}: later season", (), True),
                  "Driver": DRIVER,
                  "From": N("Constructor", lambda r: r["From_Team"]),
                  "To": N("Constructor", lambda r: r["To_Team"])},
        "edges": [("F1", "BY_DRIVER", "Driver"), ("F1", "FOR_CONSTRUCTOR", "From"),
                  ("F2", "BY_DRIVER", "Driver"), ("F2", "FOR_CONSTRUCTOR", "To")]},
    "race_fastest_lap": {
        "nodes": {"F": N("Result", lambda r: f"fastest-lap rank {r['Fastest_Lap_Rank']}: {r['Lap_Time']}",
                         ["Fastest_Lap_Rank", "Lap_Time", "On_Lap", "Avg_Speed_kph"], True),
                  "Race": RACE, "Driver": DRIVER},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver")]},
    "circuit_lap_record": {
        "nodes": {"F": N("Result", lambda r: f"lap {r['Lap_Time']}", ["Lap_Time", "Avg_Speed_kph"], True),
                  "Race": RACE, "Driver": DRIVER, "Circuit": CIRCUIT},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver"),
                  ("Race", "AT_CIRCUIT", "Circuit")]},
    "circuit_fastest_lap_leaders": {
        "nodes": {"F": N("Result", lambda r: f"{r['Fastest_Laps']} fastest laps",
                         ["Fastest_Laps", "Seasons"], True),
                  "Race": N("Race", lambda r: f"{r['Driver']}: races {', '.join(map(str, r['Seasons']))}",
                            (), True),
                  "Driver": DRIVER, "Circuit": CIRCUIT},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "BY_DRIVER", "Driver"),
                  ("Race", "AT_CIRCUIT", "Circuit")]},
    "pre_driver_form": {
        "nodes": {"F": N("Result", lambda r: f"grid {r['Grid']} → {r['Finish']}",
                         ["Grid", "Finish", "Points"], True),
                  "Race": N("Race", lambda r: f"{r['Date']} {r['Race']}"),
                  "Status": N("Status", lambda r: r["Status"])},
        "edges": [("F", "FOR_RACE", "Race"), ("F", "HAS_STATUS", "Status")]},
}
SPECS["grid_losses"] = SPECS["grid_gains"]
SPECS["race_slowest_stops"] = SPECS["race_fastest_stops"]

COLORS = {"Result": "#f4a261", "Qualifying": "#e9c46a", "PitStop": "#e76f51", "Driver": "#8ecae6",
          "Constructor": "#90be6d", "Race": "#cdb4db", "Circuit": "#b5838d", "Status": "#d9d9d9",
          "Season": "#ffd6a5"}


@dataclass
class Subgraph:
    nodes: list          # {id, label, name, properties}
    edges: list          # {source, relationship, target}


def build(template_id: str, rows: list) -> Subgraph | None:
    spec = SPECS.get(template_id)
    if spec is None or not rows:
        return None
    nodes, edges, seen_edges = {}, [], set()
    for i, row in enumerate(rows):
        ids = {}
        for alias, (label, name_fn, props, per_row) in spec["nodes"].items():
            try:
                name = name_fn(row)
            except (KeyError, TypeError):
                continue
            if name in (None, ""):
                continue
            key = (label, str(name), i if per_row else None)
            if key not in nodes:
                nodes[key] = {"id": f"n{len(nodes)}", "label": label, "name": str(name),
                              "properties": {p: row.get(p) for p in props}}
            ids[alias] = nodes[key]["id"]
        for a, rel, b in spec["edges"]:
            if a in ids and b in ids and (ids[a], rel, ids[b]) not in seen_edges:
                seen_edges.add((ids[a], rel, ids[b]))
                edges.append({"source": ids[a], "relationship": rel, "target": ids[b]})
    return Subgraph(list(nodes.values()), edges)


def _esc(s):
    return str(s).replace("\\", "\\\\").replace('"', '\\"')


def to_dot(g: Subgraph) -> str:
    lines = ["digraph G {", "  rankdir=LR; bgcolor=transparent;",
             '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
             '  edge [fontname="Helvetica", fontsize=8, color="#555555"];']
    for n in g.nodes:
        lines.append(f'  {n["id"]} [label="{_esc(n["label"])}\\n{_esc(n["name"])}", '
                     f'fillcolor="{COLORS.get(n["label"], "#eeeeee")}"];')
    for e in g.edges:
        lines.append(f'  {e["source"]} -> {e["target"]} [label="{e["relationship"]}"];')
    lines.append("}")
    return "\n".join(lines)


def statements(g: Subgraph) -> tuple[list, list]:
    """(schema patterns, instance statements)."""
    by_id = {n["id"]: n for n in g.nodes}
    patterns, inst = [], []
    for e in g.edges:
        s, t = by_id[e["source"]], by_id[e["target"]]
        p = f"({s['label']})-[:{e['relationship']}]->({t['label']})"
        if p not in patterns:
            patterns.append(p)
        inst.append(f"({s['label']} '{s['name']}')-[:{e['relationship']}]->({t['label']} '{t['name']}')")
    return patterns, inst
