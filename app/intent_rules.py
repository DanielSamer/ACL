"""Approach 1 - rule-based intent classification.

How it works
------------
1. Every intent has a list of weighted regex patterns: keywords plus paraphrase
   patterns, e.g. 'out-qualified', 'who ... more ... X or Y', 'how many GPs were held'.
2. Score of an intent = sum of the weights of its patterns that match.
3. 'Stat words' (points, wins, podiums, average finish, ...) are shared by the
   driver- and constructor-performance intents. A team name pushes the decision
   towards constructor, and a driver name or 'he/his' towards driver.
4. Decision order:
     explicit out-of-scope rule  -> out_of_scope
     no intent words + follow-up -> keep cached intent
     no F1 word at all           -> out_of_scope
     best score > 0              -> that intent (ties broken by PRIORITY)
     nothing matched             -> out_of_scope (F1, but not a supported question type)
"""
import re

from intent_common import (FOLLOWUP, OK, OUT_OF_SCOPE, IntentResult, name_found,
                           explicit_oos, has_f1_signal, is_followup, normalize,
                           resolve_followup)

# Source of the weights / patterns / priority below: our judgement. PDF 1.a requires
# 'keyword and pattern matching, including paraphrase patterns'; the words come from
# the 10 intents in intents.py and common F1 phrasing.
W = 5  # strong, intent-specific cue
M = 4  # medium cue
S = 2  # stat word (shared)

RULES = {
    "podium_prediction": [
        (W, r"\bpredict(ion|ed|s|ing)?\b"),
        (W, r"\b(chance|chances|odds|probability|likelihood|likely)\b"),
        (W, r"\b(will|would|can|could|going to)\b.{0,60}\b(podium|top (three|3)|top-three)\b"),
        (W, r"\bforecast"),
        (3, r"\bmake (it (on)?to )?the podium\b"),
    ],
    "fastest_laps": [
        (W, r"\b(fastest|quickest|best) (race |single )?laps?\b"),
        (W, r"\blap records?\b"),
        (3, r"\bfastest lap (time|speed)s?\b"),
    ],
    "pit_stops": [
        (W, r"\bpit ?stops?\b"),
        (W, r"\bpit(ted|ting|s)?\b"),
        (W, r"\bbox(ed|es)?\b"),
        (M, r"\b(stationary|service) time\b"),
        (M, r"\b(quickest|fastest|slowest|longest) stops?\b"),
        (M, r"\bstops?\b.{0,25}\b(per race|in the race|during the race|on average)\b"),
        (M, r"\bhow many stops\b"),
    ],
    "head_to_head": [
        (6, r"\b(vs\.?|versus)(?=\s|$)"),
        (6, r"\bhead[- ]to[- ]head\b"),
        (6, r"\bcompar(e|ed|ing|ison)\b"),
        (6, r"\bout-?qualif(y|ied|ies|ying)\b"),
        (6, r"\bout-?(scor|perform|rac|pac)(e|es|ed|ing)?\b"),
        (6, r"\b(finish(ed)?|end(ed)? up|came|was|were|placed) ahead\b"),
        (M, r"\bbeat\b"),
        (6, r"\b(teammate|team-mate|intra-?team) (battle|duel|fight|comparison|rivalry|war)\b"),
        (M, r"\bwho (was|did|performed) better\b"),
        (6, r"\b(who|which (one|driver)|which of)\b.{0,60}\bmore\b.{0,60}\bor\b"),
        (6, r"\b(who|which)\b.{0,40}\bor\b.{0,40}\bmore\b"),
    ],
    "qualifying_grid": [
        (M, r"\bpoles?\b"),
        (M, r"\bqualif(y|ied|ies|ying)\b"),
        (M, r"\bquali\b"),
        (M, r"\bq[123]\b"),
        (M, r"\bgrid\b"),
        (M, r"\bstart(ed|ing|s)? (from|on|in) (p\d+|\d+(st|nd|rd|th)|the front|pole|the back)\b"),
        (M, r"\bstarting (position|spot|slot|place)s?\b"),
        (M, r"\b(places?|positions?|spots?) (gained|lost|made up|climbed)\b"),
        (M, r"\b(gained|lost|made up|climbed)\b.{0,15}\b(places|positions|spots)\b"),
        (M, r"\bfront row\b"),
        (M, r"\b(top[- ]ten|final) (shoot ?out|session)\b"),
    ],
    "race_circuit_facts": [
        (M, r"\bwho won the\b.{0,40}\b(grand prix|gp|race)\b"),
        (M, r"\bwho won (at|in) [a-z]"),
        (M, r"\bwinner of\b"),
        (M, r"\b(won|win) the [a-z0-9 ]{0,30}(grand prix|gp)\b"),
        (M, r"\b(podium|top three|top 3|podium finishers|podium places|rostrum) (of|at|in|for) the\b"),
        (M, r"\bwho (was|were|finished|came) (on the podium|second|third|2nd|3rd)\b"),
        (M, r"\bwhere did\b.{0,40}\b(finish|place|end up|come)\b"),
        (M, r"\bwhat position did\b.{0,40}\b(finish|end)\b"),
        (M, r"\bresults? (of|at|in|from) the\b"),
        (M, r"\bclassification\b"),
        (M, r"\bwhere is\b"),
        (M, r"\blocat(ed|ion)\b"),
        (M, r"\b(in )?(which|what) (country|city|town)\b"),
        (M, r"\bhow many (races|grands prix|grand prix|gps|times|editions)\b.{0,50}\b(held|hosted|staged|run)\b"),
        (M, r"\bhosted\b"),
        (M, r"\b(held|staged) at\b"),
    ],
    "season_history": [
        (W, r"\bchampion(s|ship)?\b"),
        (M, r"\btitle\b"),
        (M, r"\bpoints? leader\b"),
        (M, r"\b(most|highest|top) (points|scorer)\b"),
        (M, r"\bscored the most\b"),
        (M, r"\bhow many drivers\b"),
        (M, r"\b(which|what|list( the)?|name( the)?|all( the)?) drivers\b.{0,40}\b(raced|competed|took part|drove|entered|were there|participated|were on the grid)\b"),
        (M, r"\b(changed|switched|moved|swapped|left)\b.{0,20}\b(teams?|constructors?)\b"),
        (M, r"\bteam (changes?|switch(es)?|moves?)\b"),
        (M, r"\bnew teams?\b"),
        (M, r"\bcalendar\b"),
        (M, r"\bschedule\b"),
        (M, r"\bhow many (races|rounds|grands prix|gps)\b"
            r"(?!.{0,40}\b(win|won|wins|held|hosted|staged|start|started|enter|entered|finish|finished|drive|drove|pole|poles)\b)"),
        (M, r"\b(first|last|opening|final|closing) (race|round|grand prix|event)\b"),
        (M, r"\bseason (opener|finale)\b"),
    ],
    "constructor_performance": [
        (W, r"\breliab(le|ility)\b"),
        (M, r"\bclassified (finish(es)?|results)\b"),
        (M, r"\b(dnf|retirement|failure|breakdown)s? rate\b"),
        (3, r"\bconstructors?\b"),
        (3, r"\b(team|teams)'?s? (points|wins|podiums|results|record|performance|best)\b"),
    ],
    "driver_performance": [],   # driven by STAT_RULES + driver names
}

# Stat words: count for BOTH driver_performance and constructor_performance.
# Source: our judgement - statistics words shared by driver and constructor questions.
STAT_RULES = [
    (S, r"\bpoints?\b"),
    (S, r"\b(wins?|won|victor(y|ies)|first[- ]place)\b"),
    (S, r"\b(podiums?|top[- ](three|3) finish(es)?)\b"),
    (S, r"\bcareer\b"),
    (S, r"\b(starts|races? (started|entered|contested))\b"),
    (S, r"\baverage (finish|finishing|position|result)\b"),
    (S, r"\b(record|form|results?|perform(ed|ance)?|stats|statistics)\b"),
    (S, r"\bhow (did|has|well|good)\b.{0,40}\b(do|done|did|go|gone|fare|fared|perform|performed)\b"),
    (S, r"\bbest (finish|result)\b"),
]
PRONOUN_DRIVER_RE = re.compile(r"\b(he|his|him|she|her)\b")
PRONOUN_TEAM_RE = re.compile(r"\b(they|their|them|that team|the team)\b")

# Tie-break order (most specific first)
# Source: our judgement - most specific intent first, so ties are deterministic.
PRIORITY = ["podium_prediction", "fastest_laps", "pit_stops", "head_to_head",
            "qualifying_grid", "race_circuit_facts", "season_history",
            "driver_performance", "constructor_performance"]

_COMPILED = {k: [(w, re.compile(p)) for w, p in v] for k, v in RULES.items()}
_STAT = [(w, re.compile(p)) for w, p in STAT_RULES]


def keyword_scores(norm: str) -> dict:
    """Score each intent from its own patterns + shared stat words (no names)."""
    scores = {k: sum(w for w, rx in pats if rx.search(norm)) for k, pats in _COMPILED.items()}
    stat = sum(w for w, rx in _STAT if rx.search(norm))
    scores["driver_performance"] += stat
    scores["constructor_performance"] += stat
    return scores


def add_name_boosts(norm: str, scores: dict, raw: str | None = None) -> dict:
    s = dict(scores)
    if s["driver_performance"] or s["constructor_performance"]:
        if name_found(norm, "driver", raw) or PRONOUN_DRIVER_RE.search(norm):
            s["driver_performance"] += 1
        if name_found(norm, "team", raw) or PRONOUN_TEAM_RE.search(norm):
            s["constructor_performance"] += 3
    return s


class RuleClassifier:
    name = "rule_based"

    def classify(self, message: str, cached_intent: str | None = None) -> IntentResult:
        norm = normalize(message)

        reason = explicit_oos(norm)
        if reason:
            return IntentResult("out_of_scope", OUT_OF_SCOPE, f"rule: {reason}")

        scores = keyword_scores(norm)
        intent_named = any(v > 0 for v in scores.values())
        if is_followup(norm, intent_named):
            return resolve_followup(cached_intent, "rule")

        if not has_f1_signal(norm, message):
            return IntentResult("out_of_scope", OUT_OF_SCOPE, "rule: no Formula 1 term found")

        scores = add_name_boosts(norm, scores, message)
        best = max(scores.values())
        if best <= 0:
            return IntentResult("out_of_scope", OUT_OF_SCOPE,
                                "rule: F1 message, but no supported question pattern", scores)
        label = next(k for k in PRIORITY if scores[k] == best)
        return IntentResult(label, OK, f"rule: highest pattern score ({best})", scores)


if __name__ == "__main__":
    clf = RuleClassifier()
    for q in ["How many wins did Hamilton have at Silverstone before 2020?",
              "Who finished ahead more often, Norris or Ricciardo at McLaren?",
              "What tyres did Verstappen use in Abu Dhabi 2021?",
              "And in 2020?"]:
        r = clf.classify(q, cached_intent="driver_performance")
        print(f"{q:65s} -> {r.label} [{r.status}] {r.reason}")
