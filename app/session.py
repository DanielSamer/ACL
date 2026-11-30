"""Step 3b - the session: entity cache, follow-ups and clarification turns.

One Session per chat. `process(message)` runs:

    pending clarification? -> try to use the message as the answer
    intent classifier      -> out_of_scope / rephrase end here (cache untouched)
    entity extraction      -> candidates from the message
    resolution             -> merge with cache, pick candidates, build the race
    ready | clarify        -> 'ready' updates the cache, 'clarify' asks the user

Cache rules (Section 1.b of the PDF)
  * The message's own entities always win and replace only their slot.
  * Cached slots are reused when
      (a) the classifier says it is a FOLLOW-UP ('And in 2020?', 'What about Norris?', '2021?'),
      (b) the message refers to them ('he', 'his', 'that year', 'that race', 'there'),
      (c) a REQUIRED slot is missing and the cache has it (instead of asking).
  * A new season replaces a cached range and vice versa.
  * Out-of-scope, rephrase and clarification turns never change the cache.

Ambiguity rules
  * A name with several matches ('Schumacher') is first narrowed by the year in
    the question (Mick in 2021). If several remain, we ASK, never guess.
  * Head-to-head takes exactly two drivers. A third driver makes the assistant
    ask which two (Option A).
"""
import re
from dataclasses import dataclass, field

from entity_extractor import EntityExtractor, Extraction, ORDINALS
from gazetteer import Gazetteer
from intent_common import FOLLOWUP, OK, OUT_OF_SCOPE, REPHRASE, REPHRASE_MESSAGE, normalize
from intents import INTENT_BY_LABEL, OUT_OF_SCOPE_MESSAGE

SLOTS = ("driver", "driver2", "constructor", "circuit", "race",
         "season", "year_from", "year_to", "grid", "quali_pos")
YEAR_SLOTS = ("season", "year_from", "year_to")
PARAM_NAMES = {"driver": "driverId", "driver2": "driver2Id", "constructor": "constructorId",
               "circuit": "circuitId", "race": "raceId", "season": "season",
               "year_from": "yearFrom", "year_to": "yearTo", "grid": "grid", "quali_pos": "qualiPos"}
# Source: PDF 1.b ('if a required entity is missing ... ask the user'); wording is ours.
QUESTIONS = {
    "driver": "Which driver do you mean?",
    "constructor": "Which team (constructor) do you mean?",
    "circuit": "Which circuit do you mean?",
    "race": "Which race do you mean? Please give the Grand Prix and the year, "
            "e.g. '2021 Italian Grand Prix'.",
    "season": "Which season (year) do you mean?",
    "year_from": "Which seasons do you mean? e.g. 'between 2020 and 2021'.",
}


@dataclass
class Turn:
    status: str                      # ready | clarify | out_of_scope | rephrase
    message: str = ""                # clarifying question or refusal
    intent: str | None = None
    intent_status: str | None = None
    intent_reason: str = ""
    entities: dict = field(default_factory=dict)   # slot -> {value, label, source}
    params: dict = field(default_factory=dict)     # Cypher parameters (Step 4)
    notes: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)      # snapshot for the UI


@dataclass
class Pending:
    intent: str
    ex: Extraction
    followup: bool
    forced: dict                     # choices already made: slot -> id
    slot: str | None = None          # 'choose' clarification: which slot
    candidates: list = field(default_factory=list)
    missing: list = field(default_factory=list)    # 'missing' clarification


class Clarify(Exception):
    def __init__(self, question, slot=None, candidates=(), missing=()):
        super().__init__(question)
        self.question, self.slot = question, slot
        self.candidates, self.missing = list(candidates), list(missing)


class Session:
    def __init__(self, gazetteer: Gazetteer | None = None, classifier=None):
        self.g = gazetteer or Gazetteer.load()
        self.extractor = EntityExtractor(self.g)
        self.classifier = classifier
        self.cache: dict = {}
        self.cached_intent: str | None = None
        self.pending: Pending | None = None

    # ================================================================ public
    def process(self, message: str, intent_result=None) -> Turn:
        """Handle one user message. `intent_result` can be passed in (tests / UI)."""
        p, self.pending = self.pending, None

        if p and p.slot:                                     # "Which Schumacher?" -> "Michael"
            choice = self._match_choice(message, p)
            if choice is not None:
                return self._run(p.intent, p.ex, p.followup, {**p.forced, p.slot: choice},
                                 intent_status="clarified", reason="answer to clarification")

        ir = intent_result or self.classifier.classify(message, self.cached_intent)
        if p and p.missing and ir.status != OK:              # "Which season?" -> "2019"
            ex2 = self.extractor.extract(message)
            if self._fills(ex2, p.missing):
                ex = self._combine(p.ex, ex2, p.missing)
                return self._run(p.intent, ex, p.followup, p.forced,
                                 intent_status="clarified", reason="answer to clarification")

        if ir.status == OUT_OF_SCOPE:
            return self._turn(Turn("out_of_scope", OUT_OF_SCOPE_MESSAGE, "out_of_scope",
                                   ir.status, ir.reason))
        if ir.status == REPHRASE:
            return self._turn(Turn("rephrase", REPHRASE_MESSAGE, None, ir.status, ir.reason))

        ex = self.extractor.extract(message)
        return self._run(ir.label, ex, ir.status == FOLLOWUP, {}, ir.status, ir.reason)

    def cache_view(self) -> dict:
        view = {"intent": self.cached_intent} if self.cached_intent else {}
        view.update({s: self._label(s, v) for s, v in self.cache.items()})
        return view

    def reset(self):
        self.cache, self.cached_intent, self.pending = {}, None, None

    # ================================================================ core
    def _run(self, intent, ex, followup, forced, intent_status, reason) -> Turn:
        try:
            merged, notes = self._resolve(intent, ex, followup, forced)
        except Clarify as c:
            self.pending = Pending(intent, ex, followup, forced, c.slot, c.candidates, c.missing)
            return self._turn(Turn("clarify", c.question, intent, intent_status, reason))
        for slot in self._relevant(intent):                  # update cache for this intent
            val = merged.get(slot, (None, None))[0]
            if val is None:
                self.cache.pop(slot, None)
            else:
                self.cache[slot] = val
        self.cached_intent = intent
        entities = {s: {"value": v, "label": self._label(s, v), "source": src}
                    for s, (v, src) in merged.items() if v is not None}
        params = {PARAM_NAMES[s]: e["value"] for s, e in entities.items()}
        return self._turn(Turn("ready", "", intent, intent_status, reason, entities, params, notes))

    def _turn(self, t: Turn) -> Turn:
        t.cache = self.cache_view()
        return t

    @staticmethod
    def _relevant(intent) -> set:
        spec = INTENT_BY_LABEL[intent]
        rel = {s for alt in spec.required for s in alt} | set(spec.optional)
        if "race" in rel:
            rel |= {"circuit", "season"}
        if rel & set(YEAR_SLOTS):
            rel |= set(YEAR_SLOTS)
        return rel

    def _resolve(self, intent, ex: Extraction, followup: bool, forced: dict):
        rel = self._relevant(intent)
        merged, notes = {}, []

        def inherit(slot):
            return followup or slot in ex.refs

        # ---- 1. years: a new season replaces a cached range and vice versa
        if ex.season is not None:
            years = {"season": ex.season, "year_from": None, "year_to": None}
            src = "message"
        elif ex.year_from is not None or ex.year_to is not None:
            years = {"season": None, "year_from": ex.year_from, "year_to": ex.year_to}
            src = "message"
        elif inherit("season"):
            years = {s: self.cache.get(s) for s in YEAR_SLOTS}
            src = "cache"
        else:
            years, src = {}, None
        for s, v in years.items():
            if s in rel:
                merged[s] = (v, src)
        for v in years.values():
            if v is not None and not self.g.min_year <= v <= self.g.max_year:
                notes.append(f"The knowledge graph covers {self.g.min_year}-{self.g.max_year}; "
                             f"{v} is outside that range.")
        ctx = self._year_ctx(merged)

        # ---- 2. names from the message
        drivers = ex.drivers
        if intent == "head_to_head":
            if len(drivers) > 2:
                names = ", ".join(m.text.title() for m in drivers)
                raise Clarify(f"I can compare two drivers at a time. Which two of {names} "
                              f"should I compare?", missing=["driver", "driver2"])
            for slot, m in zip(("driver", "driver2"), drivers):
                merged[slot] = (self._choose(slot, m, ctx, forced), "message")
        elif drivers and "driver" in rel:
            if len(drivers) > 1 and "driver" not in forced:
                cands = [i for m in drivers for i in m.candidates]
                raise Clarify(self._choice_question("driver", cands, "This question is about "
                              "one driver."), slot="driver", candidates=cands)
            merged["driver"] = (self._choose("driver", drivers[0], ctx, forced), "message")
        for slot, mentions in (("constructor", ex.constructors), ("circuit", ex.circuits)):
            if not mentions or slot not in rel:
                continue
            if len(mentions) > 1 and slot not in forced:
                cands = [i for m in mentions for i in m.candidates]
                raise Clarify(self._choice_question(slot, cands, f"This question is about one "
                              f"{'team' if slot == 'constructor' else slot}."),
                              slot=slot, candidates=cands)
            merged[slot] = (self._choose(slot, mentions[0], ctx, forced), "message")
        if ex.gps and "circuit" in rel and "race" not in rel and "circuit" not in merged:
            circuits = {r["circuit_id"] for r in self.g.races.values()
                        if normalize(r["name"]) in self.g.gp_names(ex.gps[0].text)}
            if len(circuits) == 1:                           # 'wins at the British GP'
                merged["circuit"] = (circuits.pop(), "message")
        for slot in ("grid", "quali_pos"):
            if slot in rel and getattr(ex, slot) is not None:
                merged[slot] = (getattr(ex, slot), "message")

        # ---- 3. reuse the cache for follow-ups and references ('he', 'that race')
        for slot in rel:
            if slot not in merged and slot not in YEAR_SLOTS and inherit(slot) \
                    and self.cache.get(slot) is not None:
                merged[slot] = (self.cache[slot], "cache")

        # ---- 4. build the race from (Grand Prix | circuit) + year
        if "race" in rel:
            self._resolve_race(ex, merged, forced, followup, notes)

        # ---- 5. required slots: fill from cache, otherwise ask
        self._check_required(intent, merged)
        return merged, notes

    # ================================================================ helpers
    def _year_ctx(self, merged):
        s = merged.get("season", (None,))[0]
        if s is not None:
            return (s, s)
        return (merged.get("year_from", (None,))[0], merged.get("year_to", (None,))[0])

    def _table(self, slot):
        return {"driver": self.g.drivers, "driver2": self.g.drivers,
                "constructor": self.g.constructors, "circuit": self.g.circuits}[slot]

    def _choose(self, slot, mention, ctx, forced):
        if slot in forced:
            return forced[slot]
        ids = mention.candidates
        if slot == "circuit" and len(ids) > 1 and ctx[0] is not None and ctx[0] == ctx[1]:
            # a country or city with several circuits: keep those that held a race that season
            hosted = [i for i in ids if self.g.races_for(ctx[0], circuit_id=i)]
            ids = hosted or ids
        if len(ids) > 1 and ctx != (None, None):              # Schumacher + 2021 -> Mick
            active = [i for i in ids if self.g.active(self._table(slot)[i], *ctx)]
            ids = active or ids
        if len(ids) == 1:
            return ids[0]
        # Strict rule (team decision): never pick between remaining matches, always ask.
        # 'Hamilton before 2020' -> Lewis Hamilton or Duncan Hamilton? The user chooses.
        raise Clarify(self._choice_question(slot, ids, f"'{mention.text.title()}' matches "
                                            f"more than one {self._kind(slot)}."),
                      slot=slot, candidates=ids)

    def _resolve_race(self, ex, merged, forced, followup, notes):
        season = merged.get("season", (None,))[0]
        if "race" in forced:
            race_id = forced["race"]
        elif ex.gps:
            gp = ex.gps[0].text
            if season is None:
                raise Clarify(f"Which year's {gp.title()} do you mean?", missing=["season"])
            races = self.g.races_for(season, gp_alias=gp)
            if not races:                                     # renamed race: same circuit
                hosts = {r["circuit_id"] for r in self.g.races.values()
                         if normalize(r["name"]) in self.g.gp_names(gp)}
                races = [r for c in hosts for r in self.g.races_for(season, circuit_id=c)]
                if len(races) == 1:
                    notes.append(f"No race called '{gp.title()}' in {season}; using "
                                 f"{self.g.race_label(races[0])} at the same circuit.")
            if not races:
                raise Clarify(f"I couldn't find a {gp.title()} in {season} in the knowledge "
                              f"graph. Which year do you mean?", missing=["season"])
            race_id = self._pick_race(races)
        elif followup and self.cache.get("race") and not ex.circuits \
                and merged.get("season", (None, None))[1] == "message":
            old = self.g.races[self.cache["race"]]           # 'And in 2020?' after a race
            races = self.g.races_for(season, gp_alias=normalize(old["name"]))
            if not races:
                raise Clarify(f"There is no {old['name']} in {season} in the knowledge graph. "
                              f"Which race do you mean?", missing=["race"])
            race_id = self._pick_race(races)
        elif merged.get("circuit", (None, None))[1] == "message" or \
                (merged.get("season", (None, None))[1] == "message" and "circuit" in merged):
            circuit = merged.get("circuit", (None,))[0]
            if circuit is None or season is None:
                return
            races = self.g.races_for(season, circuit_id=circuit)
            if not races:
                notes.append(f"No race at {self.g.circuits[circuit]['name']} in {season} "
                             f"in the knowledge graph.")
                merged.pop("race", None)
                return
            race_id = self._pick_race(races)
        else:
            return                                            # keep inherited race, if any
        race = self.g.races[race_id]
        merged["race"] = (race_id, "message")
        merged["season"] = (race["year"], merged.get("season", (None, "race"))[1] or "race")
        merged["circuit"] = (race["circuit_id"], merged.get("circuit", (None, "race"))[1] or "race")
        for s in ("year_from", "year_to"):
            merged[s] = (None, None)

    def _pick_race(self, races):
        if len(races) == 1:
            return races[0]["id"]
        ids = [r["id"] for r in races]
        raise Clarify(self._choice_question("race", ids, f"{len(ids)} races match."),
                      slot="race", candidates=ids)

    def _check_required(self, intent, merged):
        alts = INTENT_BY_LABEL[intent].required
        if not alts:
            return
        have = lambda s: merged.get(s, (None,))[0] is not None          # noqa: E731
        if any(all(have(s) for s in alt) for alt in alts):
            return
        for alt in alts:                                    # rule (c): fill from the cache
            if all(have(s) or self._cache_fits(s, merged) for s in alt):
                for s in alt:
                    if not have(s):
                        merged[s] = (self.cache[s], "cache")
                return
        first = alts[0]
        missing = [s for s in first if not have(s)]
        if intent == "head_to_head" and missing == ["driver2"]:
            name = self._label("driver", merged["driver"][0])
            raise Clarify(f"Which driver should I compare {name} with?", missing=["driver2"])
        if intent == "podium_prediction" and "race" in missing:
            raise Clarify("Which race should I predict? Please give the Grand Prix and the year, "
                          "e.g. '2024 Miami Grand Prix'.", missing=missing)
        raise Clarify(QUESTIONS.get(missing[0], f"Please tell me the {missing[0]}."),
                      missing=missing)

    def _cache_fits(self, slot, merged) -> bool:
        """Can the cached value fill a missing required slot without contradicting the message?
        A cached race must match the season / circuit the message names: after
        'Pit stops at the 1995 Monaco GP', 'Who won in Mexico in 2021?' must NOT reuse
        the 1995 Monaco race."""
        val = self.cache.get(slot)
        if val is None:
            return False
        season, src = merged.get("season", (None, None))
        cached_race = self.g.races.get(self.cache.get("race")) if self.cache.get("race") else None
        if slot == "race":
            race = self.g.races[val]
            circuit, csrc = merged.get("circuit", (None, None))
            if season is not None and src == "message" and race["year"] != season:
                return False
            if circuit is not None and csrc == "message" and race["circuit_id"] != circuit:
                return False
        if slot == "circuit" and cached_race and season is not None and src == "message" \
                and cached_race["year"] != season:
            return False      # 'Who won in 2021?' after the 1995 Monaco GP -> ask, don't assume Monaco
        return True

    # ---------------------------------------------------------------- clarification replies
    def _choice_question(self, slot, ids, lead):
        opts = "; ".join(f"{n}) {self._label(slot, i)}" for n, i in enumerate(ids, 1))
        return f"{lead} Which one do you mean? {opts}"

    def _match_choice(self, message, p: Pending):
        text = normalize(message)
        if len(text.split()) > 5:
            # A full sentence is a NEW question, not an answer to "Which one do you mean?"
            # ('How many wins did Lewis Hamilton get between 2014 and 2020?' mentions a
            # candidate but must be processed as a new question with its own years).
            return None
        m = re.search(r"\b(\d{1,2})\b", text)
        if m and 1 <= int(m.group(1)) <= len(p.candidates) and len(text) <= 12:
            return p.candidates[int(m.group(1)) - 1]
        for n, word in enumerate(ORDINALS[:len(p.candidates)]):
            if re.search(rf"\b(the )?{word}( one)?\b", text) and len(text.split()) <= 4:
                return p.candidates[n]
        hits = [i for i in p.candidates if any(re.search(rf"\b{re.escape(k)}\b", text)
                                               for k in self._keys(p.slot, i))]
        return hits[0] if len(hits) == 1 else None

    def _keys(self, slot, i):
        if slot in ("driver", "driver2"):
            d = self.g.drivers[i]
            return {normalize(d["forename"]), normalize(f'{d["forename"]} {d["surname"]}')}
        if slot == "constructor":
            return {normalize(self.g.constructors[i]["name"])}
        if slot == "circuit":
            c = self.g.circuits[i]
            return {normalize(c["name"]), normalize(c.get("location") or "")} - {""}
        if slot == "race":
            r = self.g.races[i]
            return {normalize(r["name"]), normalize(r["name"]).replace(" grand prix", "")}
        return set()

    @staticmethod
    def _fills(ex2: Extraction, missing):
        checks = {"driver": bool(ex2.drivers), "driver2": bool(ex2.drivers),
                  "constructor": bool(ex2.constructors), "circuit": bool(ex2.circuits),
                  "race": bool(ex2.gps) or bool(ex2.circuits), "season": ex2.has_years,
                  "year_from": ex2.has_years, "year_to": ex2.has_years}
        return any(checks.get(s, False) for s in missing)

    @staticmethod
    def _combine(ex: Extraction, ex2: Extraction, missing):
        """Add the clarification reply to the original extraction."""
        new = Extraction(list(ex.drivers), list(ex.constructors), list(ex.circuits), list(ex.gps),
                         ex.season, ex.year_from, ex.year_to, ex.grid, ex.quali_pos, set(ex.refs))
        if missing == ["driver2"]:
            new.drivers += ex2.drivers                        # 'compare Norris with ...' -> 'Piastri'
            return new
        for name in ("drivers", "constructors", "circuits", "gps"):
            if getattr(ex2, name):
                setattr(new, name, list(getattr(ex2, name)))  # the reply replaces that kind
        for name in ("season", "year_from", "year_to", "grid", "quali_pos"):
            if getattr(ex2, name) is not None:
                setattr(new, name, getattr(ex2, name))
        if ex2.season is not None:
            new.year_from = new.year_to = None
        return new

    # ---------------------------------------------------------------- labels
    @staticmethod
    def _kind(slot):
        return {"driver": "driver", "driver2": "driver", "constructor": "team",
                "circuit": "circuit", "race": "race"}.get(slot, slot)

    def _label(self, slot, v):
        if v is None:
            return None
        if slot in ("driver", "driver2"):
            return self.g.driver_label(v)
        if slot == "constructor":
            return self.g.constructor_label(v)
        if slot == "circuit":
            return self.g.circuit_label(v)
        if slot == "race":
            return self.g.race_label(self.g.races[v])
        return str(v)
