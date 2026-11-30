"""Pieces shared by BOTH intent classifiers (rule-based and embedding).

* normalize()          - lower-case, strip accents and punctuation noise
* IntentResult         - what every classifier returns
* explicit_oos()       - RULE evidence that a message is out of scope
* has_f1_signal()      - RULE: does the message mention anything Formula 1?
* is_followup()        - RULE: is this a follow-up that names no new intent?

Why these are rules and not similarity: the PDF says a message must not be marked
out of scope by embedding similarity alone, so out-of-scope always needs one of
these rule checks to fire.
"""
import re
import unicodedata
from dataclasses import dataclass, field

from f1_lexicon import CIRCUITS, CONSTRUCTORS, DRIVERS, F1_TERMS, NON_F1_TERMS

# Status values a classifier can return
OK = "ok"                    # confident intent
FOLLOWUP = "followup"        # no new intent named -> keep the cached intent
REPHRASE = "rephrase"        # not sure -> ask the user to rephrase
OUT_OF_SCOPE = "out_of_scope"

REPHRASE_MESSAGE = ("Sorry, I'm not sure what you're asking. Could you rephrase it? "
                    "For example: 'How many podiums did Leclerc get in 2022?'")


@dataclass
class IntentResult:
    label: str | None        # intent label, or None when status == REPHRASE
    status: str              # OK / FOLLOWUP / REPHRASE / OUT_OF_SCOPE
    reason: str = ""         # human-readable why (shown in the retrieval trace)
    scores: dict = field(default_factory=dict)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = text.replace("–", "-").replace("—", "-")      # en/em dash: 2014–2021
    text = re.sub(r"[^a-z0-9'\-\s\.\?]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _alternation(words):
    words = sorted(set(words), key=len, reverse=True)
    return r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b"


F1_TERM_RE = re.compile(_alternation(F1_TERMS))
NON_F1_RE = re.compile(_alternation(NON_F1_TERMS))
YEAR_RE = re.compile(r"\b(19[5-9]\d|20\d\d)\b")

# --- names: from the knowledge graph -----------------------------------------
# Driver / team / circuit names come from data/gazetteer.json, built from the Neo4j graph
# (861 drivers, 212 constructors, 77 circuits + aliases), the same names Step 3 uses.
# The short lists in f1_lexicon.py are only a fallback if the gazetteer cannot be loaded.
# Names that are ordinary English words ('Speed', 'Hill', 'Era') only count when written
# with a capital letter and not as the first word of a sentence (gazetteer.COMMON_WORDS).
_NAMES = None
_KINDS = ("circuit", "team", "driver")      # masking order: 'red bull ring' is a circuit


def _names():
    global _NAMES
    if _NAMES is None:
        kinds = {"driver": set(DRIVERS), "team": set(CONSTRUCTORS), "circuit": set(CIRCUITS)}
        capital, common = {}, set()
        try:
            from gazetteer import COMMON_WORDS, Gazetteer     # lazy: gazetteer imports us
            g = Gazetteer.load()
            common = COMMON_WORDS | g.capital_only
            kmap = {"driver": "driver", "constructor": "team", "circuit": "circuit"}
            for alias, ents in g.alias_index.items():
                for k, _ in ents:
                    if k in kmap:
                        kinds[kmap[k]].add(alias)
        except Exception as exc:                              # still works with the fallback
            print(f"[intent] gazetteer not loaded ({exc}); using the short fallback name lists")
        for kind in ("driver", "team", "circuit"):        # 'Hill': a driver before the team
            for w in kinds[kind] & common:
                capital.setdefault(w, kind)
        for kind in _KINDS:
            kinds[kind] -= common
        regexes = {k: re.compile(_alternation(v)) for k, v in kinds.items()}
        cap_re = re.compile(r"\b(" + "|".join(re.escape(w.capitalize()) for w in
                                              sorted(capital, key=len, reverse=True)) + r")\b") \
            if capital else None
        _NAMES = (regexes, cap_re, capital)
    return _NAMES


def _strip_accents(text: str) -> str:
    """'Gené' -> 'Gene', keeping upper/lower case (needed for the capital-letter check)."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _capital_spans(raw: str | None) -> list:
    """Common-word names written as names: 'Speed' mid-sentence counts, 'speed' does not.
    Returns (start, end, word) on the accent-stripped message."""
    _, cap_re, _ = _names()
    if not raw or cap_re is None:
        return []
    text = _strip_accents(raw)
    spans = []
    for m in cap_re.finditer(text):
        before = text[:m.start()].rstrip()
        if before and before[-1] not in ".?!":
            spans.append((m.start(), m.end(), m.group(1).lower()))
    return spans


def _capital_hits(raw: str | None) -> list:
    return [w for _, _, w in _capital_spans(raw)]


def name_found(norm: str, kind: str, raw: str | None = None) -> bool:
    """Is there a driver / team / circuit name in the message?"""
    regexes, _, capital = _names()
    return bool(regexes[kind].search(norm)) or any(capital[w] == kind for w in _capital_hits(raw))


def mask_entities(text: str) -> str:
    """Replace names and years with their slot type before embedding.

    'How many poles did Charles Leclerc get in 2019?' -> 'how many poles did driver get in year?'
    Without this, the embedding model matched on names/years instead of on the
    question type (leave-one-out accuracy 37-54% -> 68-77%, see docs/intent_classification.md).
    """
    regexes, _, capital = _names()
    raw = _strip_accents(text)
    for start, end, w in reversed(_capital_spans(text)):      # replace THAT occurrence only
        raw = raw[:start] + f" {capital[w]} " + raw[end:]
    n = normalize(raw)
    n = YEAR_RE.sub(" year ", n)
    for kind in _KINDS:
        n = regexes[kind].sub(f" {kind} ", n)
    n = re.sub(r"\s+", " ", n).strip()
    n = re.sub(r"\b(driver|team|circuit|year)( \1\b)+", r"\1", n)   # 'driver driver' -> 'driver'
    return n


def has_f1_signal(norm: str, raw: str | None = None) -> bool:
    """RULE: an F1 word, or a driver / team / circuit name from the graph."""
    return bool(F1_TERM_RE.search(norm)) or any(name_found(norm, k, raw) for k in _KINDS)


# F1 questions whose data is NOT in the Milestone 2 graph
# Sources of the refused F1 topics:
#   standings, sprints, lap-by-lap / laps led -> Milestone 2 PDF: driver_standings,
#       constructor_standings, sprint_results and lap_times are NOT part of the knowledge graph
#   tyres, weather, money, overtakes, safety car, penalties, DRS, upgrades -> in none of the
#       14 dataset tables (Milestone 1 PDF table list)
#   biography (born, nationality, age) -> stored, but none of our question types answers it
#   opinions, personal life -> our judgement: the graph holds facts, not opinions
_OOS_F1_PATTERNS = [
    r"\bstandings?\b", r"\bafter (round|race) \d+", r"\bsprints?\b",
    r"\btyres?\b", r"\btires?\b", r"\bcompounds?\b",
    r"\bweather\b", r"\brain(ed|ing|y)?\b", r"\btemperature\b",
    r"\blap[- ]by[- ]lap\b", r"\bsectors?\b", r"\b(on|during) lap \d+",
    r"\b(led|lead|leading)\b.{0,30}\blaps?\b", r"\blaps?\b.{0,30}\b(led|lead)\b",  # laps led: lap_times (not in KG)
    # biography: Driver.dob / nationality exist, but none of our question types answers them
    r"\bborn\b", r"\bbirth", r"\bhometown\b", r"\bhow old\b", r"\bage of\b", r"\bnationality\b",
    r"\bsalar(y|ies)\b", r"\bcontracts?\b", r"\bnet worth\b", r"\bpaid\b", r"\bmoney\b",
    r"\bbudget\b", r"\bcost cap\b", r"\bsponsors?\b", r"\blivery\b",
    r"\bovertakes?\b", r"\bovertaking\b", r"\bsafety car\b", r"\bred flags?\b",
    # 'top speed' only WITHOUT a lap: the graph stores fastestLapSpeed (the speed of a
    # race's fastest lap), not a car's top speed. 'top speed of the fastest lap' is answered.
    r"^(?!.*\blaps?\b).*\btop speeds?\b",
    r"\bpenalt(y|ies)\b", r"\bdrs\b", r"\bengine supplier\b", r"\bupgrades?\b",
    r"\b(greatest|best) (driver|team|racer)s?\b.*\b(ever|of all time|in history)\b",
    r"\bgoat\b", r"\bfavou?rite\b", r"\byour opinion\b", r"\bmarried\b", r"\bgirlfriend\b", r"\bwife\b", r"\binstagram\b",
]
OOS_F1_RE = re.compile("|".join(_OOS_F1_PATTERNS))


def explicit_oos(norm: str) -> str | None:
    """Return a reason string if a rule says the message is out of scope."""
    m = NON_F1_RE.search(norm)
    if m:
        return f"not about Formula 1 ('{m.group(0)}')"
    m = OOS_F1_RE.search(norm)
    if m:
        return f"F1 topic not in the knowledge graph ('{m.group(0)}')"
    return None


# --- answerable words (option C) --------------------------------------------
# Words that ask for something the Milestone 2 graph STORES. Source: the schema's
# node properties and what our 8 question types return:
#   Result   : points, position/positionOrder (finish, won, podium), grid, laps, status
#              (finished / retired / DNF / reliability), fastestLap/rank/fastestLapTime/Speed
#   Qualifying: position (pole), q1/q2/q3
#   PitStop  : stop, lap, duration
#   Race     : year, round, name, date (races held, calendar, first/last race)
#   Circuit  : name, location, country (where, located)
#   Constructor: the team a driver drove for (changed teams)
# Only properties that one of OUR question types answers count (not Driver.dob / nationality).
# A question that contains NONE of these asks for data the graph does not hold.
_ANSWERABLE_PATTERNS = [
    r"\bpoints?\b", r"\bscor(e|ed|er|es|ing)\b", r"\bwins?\b", r"\bwon\b", r"\bwinners?\b",
    r"\bvictor(y|ies)\b", r"\bpodiums?\b", r"\btop[- ]?(three|3|ten|10)\b", r"\bfirst place\b",
    r"\bfinish(ed|es|ing)?\b", r"\bpositions?\b", r"\bplaces?\b", r"\bplaced\b", r"\bresults?\b",
    r"\bclassif(ied|ication)\b", r"\bstarts?\b", r"\bstarted\b", r"\bentries\b", r"\bentered\b",
    r"\bcareer\b", r"\baverage\b", r"\brecord\b", r"\bdebut\b", r"\bhow many\b", r"\bhow often\b",
    r"\bgrid\b", r"\bgained\b", r"\blost\b", r"\bpoles?\b", r"\bqualif", r"\bquali\b", r"\bq[123]\b",
    r"\bpit", r"\bstop(s|ped|ping)?\b", r"\bbox(ed)?\b", r"\bstationary\b",
    r"\b(fastest|quickest|best)( race)?[- ]lap",
    r"\blap (record|time|speed)s?\b", r"\blaps\b",
    r"\bretire", r"\bdnfs?\b", r"\breliab", r"\bdependab", r"\bfailures?\b", r"\bmechanical\b",
    r"\bcrash", r"\baccidents?\b", r"\bcollisions?\b",
    r"\bheld\b", r"\bhosted\b", r"\bstaged\b", r"\bcalendar\b", r"\brounds?\b",
    r"\b(first|last|opening|final) (race|round|grand prix)\b", r"\bopened\b", r"\bseason\b",
    r"\bwhere (is|was|are|did|does)\b", r"\blocat", r"\bcountry\b", r"\bcity\b",
    r"\bchampions?(hip)?\b", r"\btitles?\b", r"\bleader\b", r"\btopped\b",
    r"\b(changed|switched|moved|joined|left) (to )?((a|another|different|new) )*(teams?|constructors?)\b",
    r"\bdrove for\b", r"\braced\b", r"\bcompeted\b", r"\btook part\b", r"\bline-?up\b",
    r"\bteammates?\b", r"\bvs\b", r"\bversus\b", r"\bcompar", r"\bahead\b", r"\bbeat\b",
    r"\bout-?(qualif|scor|perform)", r"\bin front\b", r"\bagainst\b", r"\bstack up\b",
    r"\bon top\b", r"\bupper hand\b",
    r"\bpredict", r"\bmodel\b", r"\bchances?\b", r"\bprobability\b", r"\bodds\b", r"\blikely\b", r"\bforecast\b",
    # NOT nationality / born / age: the graph stores them (Driver.nationality, dob) but none
    # of our question types answers them, so such questions are refused (option C).
    r"\bperform", r"\bhow (did|has|have|well)\b", r"\bstats?\b", r"\bstatistics\b",
]
ANSWERABLE_RE = re.compile("|".join(_ANSWERABLE_PATTERNS))


def has_answerable_cue(norm: str) -> bool:
    """RULE: does the question ask for something the graph stores?"""
    return bool(ANSWERABLE_RE.search(norm))


# --- follow-ups -------------------------------------------------------------
# Source: PDF 1.a/1.b follow-up examples ('And in 2020?', 'What about Norris?', '2021?').
# The cue words themselves are our judgement.
_FOLLOWUP_CUE_RE = re.compile(
    r"^(and|what about|how about|and what about|what of|same (for|but|with)|now|then|"
    r"ok(ay)? (and|what about)|also|for)\b")
_STOPWORDS = set("and what about how the a an in for of at to with same but now then "
                 "ok okay also is was were did do does it that this one season year".split())


def is_followup(norm: str, intent_named: bool) -> bool:
    """A follow-up names no new intent: 'And in 2020?', 'What about Norris?', '2021?'.

    `intent_named` is True when the classifier found words that name an intent
    (e.g. 'points', 'pole', 'pit stop'): then it is NOT an intent follow-up, even if it
    reuses cached entities ('How many points did he score in 2019?').
    """
    if intent_named:
        return False
    content = [t for t in re.findall(r"[a-z0-9']+", norm) if t not in _STOPWORDS]
    short = len(content) <= 3
    return bool(_FOLLOWUP_CUE_RE.search(norm)) or (short and (
        YEAR_RE.search(norm) or any(name_found(norm, k) for k in _KINDS)))


def resolve_followup(cached_intent: str | None, reason_prefix: str) -> IntentResult:
    if cached_intent:
        return IntentResult(cached_intent, FOLLOWUP,
                            f"{reason_prefix}: follow-up with no new intent, kept cached intent")
    return IntentResult(None, REPHRASE, f"{reason_prefix}: follow-up but no cached intent")
