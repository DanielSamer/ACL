"""Gazetteer: every name the assistant can recognise, built from the knowledge graph.

data/gazetteer.json is produced by build_gazetteer.py from the Neo4j graph (or the CSVs).
This module loads it and builds an ALIAS INDEX: alias text -> entities.

Aliases generated per entity type
  Driver      : full name, surname, driverRef ('max_verstappen' -> 'max verstappen'),
                + nicknames ('checo', 'kimi'). Surnames that are normal English words
                ('Hill', 'May', 'Hunt') only count when written with a capital letter.
  Constructor : name, constructorRef, compact form ('redbull', 'astonmartin'),
                + aliases ('mercedes amg', 'rbr', 'red bull racing').
  Circuit     : circuit name, short name without generic words, circuitRef, city
                (circuit_loc), + aliases ('cota', 'abu dhabi', 'spa-francorchamps').
  Grand Prix  : every race name ('british grand prix'), + renamed races
                ('brazilian grand prix' also finds 'Sao Paulo Grand Prix').
"""
import json
import os
import re
from collections import defaultdict

from intent_common import normalize

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "..", "data", "gazetteer.json")
FIXTURE_PATH = os.path.join(HERE, "..", "eval", "fixture_gazetteer.json")

# ---------------------------------------------------------------- manual aliases
# Source: our judgement - common fan nicknames. They only ADD a candidate; an ambiguous
# result is still asked ('Lewis' = Lewis Hamilton or Jackie Lewis).
DRIVER_NICKNAMES = {          # alias -> driverRef (adds a candidate, never forces one)
    "lewis": "hamilton", "max": "max_verstappen", "checo": "perez", "kimi": "raikkonen",
    "seb": "vettel", "lando": "norris", "charles": "leclerc", "fernando": "alonso",
    "nando": "alonso", "carlos": "sainz", "george": "russell", "oscar": "piastri",
    "valtteri": "bottas", "danny ric": "ricciardo", "schumi": "michael_schumacher",
}
# Source: PDF 1.b gives 'redbull' and 'mercedes amg'; the others are our judgement.
CONSTRUCTOR_ALIASES = {       # alias -> constructorRef
    "mercedes amg": "mercedes", "merc": "mercedes", "amg": "mercedes",
    "red bull racing": "red_bull", "rbr": "red_bull", "redbull": "red_bull",
    "scuderia ferrari": "ferrari", "aston": "aston_martin", "visa cash app rb": "rb",
    "racing bulls": "rb", "alpha tauri": "alphatauri", "kick sauber": "sauber",
}
# Source: PDF 1.b ('a circuit name or city'); the alias choices are our judgement.
CIRCUIT_ALIASES = {           # alias -> circuitRef
    "cota": "americas", "austin": "americas", "circuit of the americas": "americas",
    "abu dhabi": "yas_marina", "yas marina": "yas_marina", "lusail": "losail",
    "qatar": "losail", "spielberg": "red_bull_ring", "a1 ring": "red_bull_ring",
    "montreal": "villeneuve", "spa-francorchamps": "spa", "spa francorchamps": "spa",
    "monte carlo": "monaco", "monte-carlo": "monaco", "budapest": "hungaroring",
    "barcelona": "catalunya", "montmelo": "catalunya", "melbourne": "albert_park",
    "albert park": "albert_park", "mexico city": "rodriguez", "hermanos rodriguez": "rodriguez",
    "singapore": "marina_bay", "marina bay": "marina_bay", "sakhir": "bahrain",
    "le castellet": "ricard", "paul ricard": "ricard", "portimao": "portimao",
    "algarve": "portimao", "sochi": "sochi", "interlagos": "interlagos", "sao paulo": "interlagos",
    "jeddah": "jeddah", "baku": "baku", "zandvoort": "zandvoort", "imola": "imola",
    "las vegas": "vegas", "vegas": "vegas", "miami": "miami", "suzuka": "suzuka",
}
# Source: the graph's race names (races renamed over the years) + our judgement.
GP_SYNONYMS = {               # user wording -> extra official race names to try
    "brazilian grand prix": ["sao paulo grand prix"],
    "sao paulo grand prix": ["brazilian grand prix"],
    "mexican grand prix": ["mexico city grand prix"],
    "mexico city grand prix": ["mexican grand prix"],
    "us grand prix": ["united states grand prix"],
    "usa grand prix": ["united states grand prix"],
    "american grand prix": ["united states grand prix"],
    "austin grand prix": ["united states grand prix"],
    "vegas grand prix": ["las vegas grand prix"],
    "saudi grand prix": ["saudi arabian grand prix"],
    "imola grand prix": ["emilia romagna grand prix", "san marino grand prix"],
}
# English words that are also F1 driver / team / circuit names: they only count as a name
# when written with a capital letter (not as the first word of a sentence).
# Source: every short alias in data/gazetteer.json (built from the graph) was reviewed by hand,
# and the ones that are ordinary English words are listed here (our judgement, not the PDF).
COMMON_WORDS = set("""
may will hill hunt love bell ward rose fry hall young brown field wood stuck lane gray grey
mass moss park long small white black green king best ball more pace miles gaze start parks
bird gardner morgan cross stone rich
driver said speed force south courage prophet trimmer ruby lovely craft cannon palm grim drake
duke sharp banks barber turner walker parker carter fisher england ireland holland trips tingle
monarch shelly terra rosa gene james marsh gamble reed pic
march life token point spirit shadow eagle wolf pacific era bar re ram rae elder trojan scarab
ensign onyx arrows virgin manor brawn
fair kent charade
""".split())
# Other names for the circuit_country values stored in the graph ('UK', 'USA', 'UAE').
# Not 'us' (the pronoun) and not 'england' (also the driver Paul England).
COUNTRY_SYNONYMS = {
    "UK": ["united kingdom", "britain", "great britain"],
    "USA": ["united states", "america"],
    "UAE": ["united arab emirates", "emirates"],
}
# Source: our judgement - generic words removed to get a short circuit name
# ('Autodromo Nazionale di Monza' -> 'monza').
GENERIC_CIRCUIT_WORDS = set("""circuit circuito autodromo autodromo internacional international
nazionale di de del do da du la le the of park street raceway speedway grand prix enzo e
dino""".split())      # NOT 'ring': 'Red Bull Ring' must not shrink to the team 'red bull'


def _clean(s):
    return normalize(str(s)).replace("_", " ").strip(" .?")


class Gazetteer:
    def __init__(self, data: dict):
        self.meta = data.get("meta", {})
        self.drivers = {d["id"]: d for d in data["drivers"]}
        self.constructors = {c["id"]: c for c in data["constructors"]}
        self.circuits = {c["id"]: c for c in data["circuits"]}
        self.races = {r["id"]: r for r in data["races"]}
        self.min_year = self.meta.get("min_year", min(r["year"] for r in self.races.values()))
        self.max_year = self.meta.get("max_year", max(r["year"] for r in self.races.values()))
        for c in self.circuits.values():           # years a circuit hosted a race
            yrs = [r["year"] for r in self.races.values() if r["circuit_id"] == c["id"]]
            c.setdefault("first_year", min(yrs) if yrs else None)
            c.setdefault("last_year", max(yrs) if yrs else None)
        self.alias_index = defaultdict(set)     # alias -> {(type, id_or_name)}
        self.capital_only = set()               # aliases that need a capital letter
        self._build()

    # ------------------------------------------------------------ loading
    @classmethod
    def load(cls, path=None):
        path = path or (DEFAULT_PATH if os.path.exists(DEFAULT_PATH) else FIXTURE_PATH)
        with open(path, encoding="utf-8") as f:
            g = cls(json.load(f))
        g.path = os.path.abspath(path)
        return g

    # ------------------------------------------------------------ alias index
    def _add(self, alias, kind, key):
        alias = _clean(alias)
        if len(alias) < 2 or alias.isdigit():
            return
        self.alias_index[alias].add((kind, key))
        if alias in COMMON_WORDS:                 # 'speed', 'era', 'fair' need a capital
            self.capital_only.add(alias)

    def _build(self):
        ref = defaultdict(dict)
        for d in self.drivers.values():
            ref["driver"][d["ref"]] = d["id"]
            self._add(f'{d["forename"]} {d["surname"]}', "driver", d["id"])
            self._add(d["ref"], "driver", d["id"])
            sur = _clean(d["surname"])
            self._add(sur, "driver", d["id"])
            if sur in COMMON_WORDS:
                self.capital_only.add(sur)
        surnames = {_clean(d["surname"]) for d in self.drivers.values()}
        for c in self.constructors.values():
            ref["constructor"][c["ref"]] = c["id"]
            name = _clean(c["name"])
            core = " ".join(w for w in name.split() if w not in {"f1", "team", "racing", "scuderia"})
            for a in (name, c["ref"], name.replace(" ", ""), core):   # 'Haas F1 Team' -> 'haas'
                self._add(a, "constructor", c["id"])
            if name in COMMON_WORDS:
                self.capital_only.add(name)
        # Short circuit aliases must not take a team's or driver's name:
        # 'Autodromo Enzo e Dino Ferrari' -> core 'ferrari' would steal the TEAM Ferrari.
        taken = surnames | {a for a, e in self.alias_index.items()
                            if any(k == "constructor" for k, _ in e)}
        for c in self.circuits.values():
            ref["circuit"][c["ref"]] = c["id"]
            name = _clean(c["name"])
            self._add(name, "circuit", c["id"])
            for short in (c["ref"], c.get("location"),
                          " ".join(w for w in name.split() if w not in GENERIC_CIRCUIT_WORDS)):
                if short and _clean(short) != name and _clean(short) not in taken:
                    self._add(short, "circuit", c["id"])
            # Country -> every circuit in it ('Who won in Mexico in 2021?'). A country with
            # several circuits is narrowed by the season, or the user is asked (session.py).
            country = c.get("country")
            for alias in [country] + COUNTRY_SYNONYMS.get(country, []):
                if alias and _clean(alias) not in taken:
                    self._add(alias, "circuit", c["id"])
        for r in self.races.values():
            self._add(r["name"], "gp", _clean(r["name"]))
        for user, names in GP_SYNONYMS.items():
            if any(n in self.alias_index for n in names):
                self._add(user, "gp", user)
        for kind, table in (("driver", DRIVER_NICKNAMES), ("constructor", CONSTRUCTOR_ALIASES),
                            ("circuit", CIRCUIT_ALIASES)):
            for alias, r in table.items():
                if r in ref[kind]:
                    self._add(alias, kind, ref[kind][r])
        aliases = sorted(self.alias_index, key=len, reverse=True)
        self.alias_re = re.compile(r"(?<![a-z0-9])(?:" + "|".join(map(re.escape, aliases))
                                   + r")(?![a-z0-9])")

    # ------------------------------------------------------------ helpers
    def gp_names(self, gp_alias: str) -> list:
        """'brazilian grand prix' -> ['brazilian grand prix', 'sao paulo grand prix']."""
        return [gp_alias] + GP_SYNONYMS.get(gp_alias, [])

    def races_for(self, year, gp_alias=None, circuit_id=None) -> list:
        names = set(self.gp_names(gp_alias)) if gp_alias else None
        out = [r for r in self.races.values() if r["year"] == year
               and (names is None or _clean(r["name"]) in names)
               and (circuit_id is None or r["circuit_id"] == circuit_id)]
        return sorted(out, key=lambda r: r.get("round", 0))

    def active(self, ent: dict, year_from, year_to) -> bool:
        fy, ly = ent.get("first_year"), ent.get("last_year")
        if fy is None or ly is None:
            return True
        return not (year_to is not None and fy > year_to) and \
            not (year_from is not None and ly < year_from)

    def driver_label(self, i):
        d = self.drivers[i]
        yrs = f' ({d["first_year"]}–{d["last_year"]})' if d.get("first_year") else ""
        return f'{d["forename"]} {d["surname"]}{yrs}'

    def constructor_label(self, i):
        c = self.constructors[i]
        yrs = f' ({c["first_year"]}–{c["last_year"]})' if c.get("first_year") else ""
        return f'{c["name"]}{yrs}'

    def circuit_label(self, i):
        c = self.circuits[i]
        return f'{c["name"]} ({c.get("location")}, {c.get("country")})'

    def race_label(self, r):
        return f'{r["year"]} {r["name"]}'
