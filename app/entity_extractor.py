"""Step 3a - entity extraction from ONE message (no cache, no decisions).

Finds, in order of appearance:
  drivers, constructors, circuits   -> each mention keeps ALL matching candidates
  Grand Prix names                  -> 'german grand prix' (year resolved later)
  season / year range               -> 2019 | between 2014 and 2021 | since 2015 | before 2020
  grid, quali_pos                   -> 'starting P3', 'qualified 5th', 'from pole'
  references                        -> 'he', 'that year', 'that race' (use the cache)

Choosing between candidates (e.g. 3 Schumachers), filling slots from the cache and
asking clarifying questions happen in session.py.
"""
import re
from dataclasses import dataclass, field

from gazetteer import Gazetteer
from intent_common import _strip_accents, normalize

Y = r"(19[5-9]\d|20\d\d)"
ORDINALS = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
            "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
            "twentieth").split()
NUM = r"(p\d{1,2}|\d{1,2}(?:st|nd|rd|th)?|" + "|".join(ORDINALS) + r")"

# Source: PDF 4a (pre-fill the prediction form from the chat message); patterns are ours.
GRID_RES = [
    re.compile(r"\bstart(?:s|ed|ing)?\s+(?:from\s+|in\s+|on\s+|at\s+)?(?:position\s+)?" + NUM + r"(?![a-z0-9])"),
    re.compile(r"\bfrom\s+" + NUM + r"\s+on the grid\b"),
    re.compile(r"\b(?:grid (?:slot|position|spot)|on the grid in)\s+(?:of\s+)?" + NUM + r"(?![a-z0-9])"),
    re.compile(r"\bgrid\s+" + NUM + r"(?![a-z0-9])"),
]
GRID_POLE_RE = re.compile(r"\bstart(?:s|ed|ing)?\s+(?:from\s+|on\s+)?pole\b")
QUALI_RES = [
    re.compile(r"\bqualif(?:y|ies|ied|ying)\s+(?:in\s+|at\s+|as\s+)?(?:position\s+)?" + NUM + r"(?![a-z0-9])"),
    re.compile(r"\bqualifying position\s+(?:of\s+)?" + NUM + r"(?![a-z0-9])"),
]
QUALI_POLE_RE = re.compile(r"\bqualif(?:y|ies|ied|ying)\s+on\s+pole\b")

# Source: PDF 1.b example 'How many points did HE score in 2019?'; the words are ours.
REF_RES = {
    "driver": re.compile(r"\b(he|his|him|she|her|the same driver)\b"),
    "constructor": re.compile(r"\b(they|their|them|that team|the team|this team|the same team)\b"),
    "season": re.compile(r"\b(that|the same|this) (year|season)\b"),
    "race": re.compile(r"\b(that|the same|this) (race|grand prix)\b"),
    "circuit": re.compile(r"\b(that|the same|this) (circuit|track)\b|\bthere\b"),
}


def _to_int(tok: str):
    tok = tok.strip()
    if tok in ORDINALS:
        return ORDINALS.index(tok) + 1
    m = re.match(r"p?(\d{1,2})", tok)
    return int(m.group(1)) if m else None


@dataclass
class Mention:
    kind: str            # driver | constructor | circuit | gp
    text: str            # matched alias
    candidates: list     # ids (or the GP alias for kind == 'gp')


@dataclass
class Extraction:
    drivers: list = field(default_factory=list)
    constructors: list = field(default_factory=list)
    circuits: list = field(default_factory=list)
    gps: list = field(default_factory=list)
    season: int | None = None
    year_from: int | None = None
    year_to: int | None = None
    grid: int | None = None
    quali_pos: int | None = None
    refs: set = field(default_factory=set)

    @property
    def has_years(self):
        return self.season is not None or self.year_from is not None or self.year_to is not None

    def merge(self, other: "Extraction"):
        """Add what a clarification reply supplied (used by session.py)."""
        for name in ("drivers", "constructors", "circuits", "gps"):
            getattr(self, name).extend(getattr(other, name))
        for name in ("season", "year_from", "year_to", "grid", "quali_pos"):
            if getattr(other, name) is not None:
                setattr(self, name, getattr(other, name))
        if other.season is not None:
            self.year_from = self.year_to = None
        self.refs |= other.refs


class EntityExtractor:
    def __init__(self, gazetteer: Gazetteer):
        self.g = gazetteer

    # ---------------------------------------------------------------- names
    def _capitalised_in(self, raw: str, alias: str) -> bool:
        """'Hill' counts, 'hill' or a sentence-initial 'May' does not. 'Gené' counts as 'Gene'."""
        raw = _strip_accents(raw)
        for m in re.finditer(r"\b" + re.escape(alias.capitalize()) + r"\b", raw):
            before = raw[:m.start()].rstrip()
            if before and before[-1] not in ".?!":
                return True
        return False

    def _pick_kind(self, alias: str, entries: set) -> str:
        kinds = {k for k, _ in entries}
        if "gp" in kinds:
            return "gp"
        if "driver" in kinds and any(
                normalize(f'{self.g.drivers[i]["forename"]} {self.g.drivers[i]["surname"]}') == alias
                for k, i in entries if k == "driver"):
            return "driver"                     # 'gilles villeneuve' the driver, not the circuit
        for k in ("circuit", "constructor", "driver"):   # 'mclaren' -> the team
            if k in kinds:
                return k

    def _names(self, raw: str, text: str, ex: Extraction):
        for m in self.g.alias_re.finditer(text):
            alias = m.group(0)
            if alias in self.g.capital_only and not self._capitalised_in(raw, alias):
                continue
            entries = self.g.alias_index[alias]
            kind = self._pick_kind(alias, entries)
            if kind == "gp":
                ex.gps.append(Mention("gp", alias, [alias]))
                continue
            ids = sorted(i for k, i in entries if k == kind)
            target = {"driver": ex.drivers, "constructor": ex.constructors,
                      "circuit": ex.circuits}[kind]
            if not any(mm.candidates == ids for mm in target):      # 'Lewis Hamilton ... Hamilton'
                target.append(Mention(kind, alias, ids))

    # ---------------------------------------------------------------- years
    def _years(self, text: str, ex: Extraction):
        t = text
        rng = None
        for rx, fn in (
            (r"\bbetween " + Y + r" and " + Y + r"\b", lambda a, b: (a, b)),
            (r"\b(?:from |in )?" + Y + r" ?(?:-|to|until|till|through|thru) ?" + Y + r"\b",
             lambda a, b: (a, b)),
            (r"\b(?:the )?(19[5-9]0|20[0-2]0)s\b", lambda a: (a, a + 9)),
            (r"\b(?:since|from) " + Y + r"\b", lambda a: (a, None)),
            (r"\bafter " + Y + r"\b", lambda a: (a + 1, None)),
            (r"\b(?:before|prior to) " + Y + r"\b", lambda a: (None, a - 1)),
            (r"\b(?:until|up to|through|till|by) " + Y + r"\b", lambda a: (None, a)),
        ):
            m = re.search(rx, t)
            if m:
                rng = fn(*map(int, m.groups()))
                t = t[:m.start()] + " " + t[m.end():]
                break
        singles = sorted({int(y) for y in re.findall(r"\b" + Y + r"\b", t)})
        if rng:
            lo, hi = rng
            if lo is not None and hi is not None and lo > hi:
                lo, hi = hi, lo
            ex.year_from, ex.year_to = lo, hi
        elif len(singles) == 1:
            ex.season = singles[0]
        elif len(singles) > 1:                      # '2020 and 2021'
            ex.year_from, ex.year_to = singles[0], singles[-1]

    # ---------------------------------------------------------------- grid / quali
    def _grid_quali(self, text: str, ex: Extraction):
        if QUALI_POLE_RE.search(text):
            ex.quali_pos = 1
        for rx in QUALI_RES:
            m = rx.search(text)
            if m:
                ex.quali_pos = _to_int(m.group(1))
                break
        if GRID_POLE_RE.search(text):
            ex.grid = 1
        for rx in GRID_RES:
            m = rx.search(text)
            if m:
                ex.grid = _to_int(m.group(1))
                break
        for name in ("grid", "quali_pos"):
            v = getattr(ex, name)
            if v is not None and not 1 <= v <= 30:
                setattr(ex, name, None)

    # ---------------------------------------------------------------- main
    def extract(self, message: str) -> Extraction:
        text = normalize(message)
        text = re.sub(r"\bgps\b", "grands prix", re.sub(r"\bgp\b", "grand prix", text))
        ex = Extraction()
        self._names(message, text, ex)
        self._years(text, ex)
        self._grid_quali(text, ex)
        ex.refs = {slot for slot, rx in REF_RES.items() if rx.search(text)}
        return ex
