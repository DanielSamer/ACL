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
    text = re.sub(r"[^a-z0-9'\-\s\.\?]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _alternation(words):
    words = sorted(set(words), key=len, reverse=True)
    return r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b"


F1_TERM_RE = re.compile(_alternation(F1_TERMS))
DRIVER_RE = re.compile(_alternation(DRIVERS))
TEAM_RE = re.compile(_alternation(CONSTRUCTORS))
CIRCUIT_RE = re.compile(_alternation(CIRCUITS))
NON_F1_RE = re.compile(_alternation(NON_F1_TERMS))
YEAR_RE = re.compile(r"\b(19[5-9]\d|20\d\d)\b")


def mask_entities(text: str) -> str:
    """Replace names and years with their slot type before embedding.

    'How many poles did Charles Leclerc get in 2019?' -> 'how many poles did driver get in year?'
    Without this, the embedding model matched on names/years instead of on the
    question type (leave-one-out accuracy 37-54% -> 68-77%, see docs/intent_classification.md).
    """
    n = normalize(text)
    n = YEAR_RE.sub(" year ", n)
    n = CIRCUIT_RE.sub(" circuit ", n)      # before teams: 'red bull ring' is a circuit
    n = TEAM_RE.sub(" team ", n)
    n = DRIVER_RE.sub(" driver ", n)
    n = re.sub(r"\b(driver|team|circuit|year)( \1\b)+", r"\1", n)   # 'driver driver' -> 'driver'
    return re.sub(r"\s+", " ", n).strip()


def has_f1_signal(norm: str) -> bool:
    return bool(F1_TERM_RE.search(norm) or DRIVER_RE.search(norm)
                or TEAM_RE.search(norm) or CIRCUIT_RE.search(norm))


# F1 questions whose data is NOT in the Milestone 2 graph
_OOS_F1_PATTERNS = [
    r"\bstandings?\b", r"\bafter (round|race) \d+", r"\bsprints?\b",
    r"\btyres?\b", r"\btires?\b", r"\bcompounds?\b",
    r"\bweather\b", r"\brain(ed|ing|y)?\b", r"\btemperature\b",
    r"\blap[- ]by[- ]lap\b", r"\bsectors?\b", r"\b(on|during) lap \d+",
    r"\bsalar(y|ies)\b", r"\bcontracts?\b", r"\bnet worth\b", r"\bpaid\b", r"\bmoney\b",
    r"\bbudget\b", r"\bcost cap\b", r"\bsponsors?\b", r"\blivery\b",
    r"\bovertakes?\b", r"\bovertaking\b", r"\btop speed\b", r"\bsafety car\b", r"\bred flags?\b",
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


# --- follow-ups -------------------------------------------------------------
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
        YEAR_RE.search(norm) or DRIVER_RE.search(norm) or TEAM_RE.search(norm)
        or CIRCUIT_RE.search(norm)))


def resolve_followup(cached_intent: str | None, reason_prefix: str) -> IntentResult:
    if cached_intent:
        return IntentResult(cached_intent, FOLLOWUP,
                            f"{reason_prefix}: follow-up with no new intent, kept cached intent")
    return IntentResult(None, REPHRASE, f"{reason_prefix}: follow-up but no cached intent")
