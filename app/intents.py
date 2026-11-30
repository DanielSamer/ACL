"""Step 1 - the intent catalogue (single source of truth).

Every later stage reads from here:
  * the classifiers use INTENT_LABELS and each intent's description,
  * entity extraction uses `required` / `optional` to know what to ask for,
  * the retrieval layer maps each sub-question name to a Cypher template.

Human-readable version: docs/intents.md
"""
from dataclasses import dataclass, field

# Entity slots that extraction (Step 3) can fill.
ENTITY_SLOTS = (
    "driver", "driver2", "constructor", "circuit",
    "race",                      # Grand Prix name + year
    "season", "year_from", "year_to",
    "grid", "quali_pos",         # pre-race values (prediction intent only)
)


@dataclass(frozen=True)
class SubQuestion:
    name: str            # becomes the template id in Step 4
    example: str
    entities: tuple      # slots this sub-question uses
    path: str            # graph path it traverses


@dataclass(frozen=True)
class Intent:
    label: str
    family: str          # row of the Milestone 3 table
    description: str     # short description (also used by the LLM classifier)
    required: tuple      # tuple of alternatives; each alternative is a tuple of slots
    optional: tuple = ()
    sub_questions: tuple = field(default_factory=tuple)
    new_vs_m2: bool = True


INTENTS = (
    Intent(
        "driver_performance", "Driver performance",
        "Statistics for ONE driver: points, wins, podiums, starts or average finish, "
        "for a season, a year range, a circuit, or the whole career.",
        required=(("driver",),),
        optional=("season", "year_from", "year_to", "circuit"),
        new_vs_m2=False,
        sub_questions=(
            SubQuestion("driver_season_points_wins", "How many points and wins did Verstappen have in 2023?",
                        ("driver", "season"), "Result->Race->Season, Result->Driver"),
            SubQuestion("driver_podiums", "How many podiums did Leclerc get in 2022?",
                        ("driver", "season|range"), "Result->Race->Season"),
            SubQuestion("driver_at_circuit", "How many wins did Hamilton have at Silverstone before 2020?",
                        ("driver", "circuit", "year_to"), "Result->Race->Circuit"),
            SubQuestion("driver_career", "What are Alonso's career wins, podiums and starts?",
                        ("driver",), "Result->Driver"),
        )),
    Intent(
        "constructor_performance", "Constructor performance",
        "Statistics for ONE team: season points, wins/podiums, reliability (share of "
        "classified finishes) over a period, or its record at a circuit.",
        required=(("constructor",),),
        optional=("season", "year_from", "year_to", "circuit"),
        new_vs_m2=False,
        sub_questions=(
            SubQuestion("constructor_season_points", "How many points did McLaren score in 2021?",
                        ("constructor", "season"), "Result->Constructor, Result->Race->Season"),
            SubQuestion("constructor_reliability", "How reliable was Williams between 2014 and 2021?",
                        ("constructor", "year_from", "year_to"), "Result->Status, Result->Race"),
            SubQuestion("constructor_wins_podiums", "How many races did Red Bull win in 2023?",
                        ("constructor", "season"), "Result->Race->Season"),
            SubQuestion("constructor_at_circuit", "What is Ferrari's best finish at Monza since 2015?",
                        ("constructor", "circuit", "year_from"), "Result->Race->Circuit"),
        )),
    Intent(
        "head_to_head", "Head-to-head",
        "Compare TWO drivers in the races they both took part in: who finished ahead, "
        "who out-qualified whom, or who scored more points.",
        required=(("driver", "driver2"),),
        optional=("constructor", "season", "year_from", "year_to"),
        new_vs_m2=False,
        sub_questions=(
            SubQuestion("h2h_teammates", "Who finished ahead more often, Norris or Ricciardo at McLaren?",
                        ("driver", "driver2", "constructor"), "Result->Race<-Result, both ->Constructor"),
            SubQuestion("h2h_season_finishes", "Did Verstappen or Hamilton finish ahead more often in 2021?",
                        ("driver", "driver2", "season"), "Result->Race->Season<-Race<-Result"),
            SubQuestion("h2h_qualifying", "Who out-qualified whom more, Leclerc or Sainz in 2022?",
                        ("driver", "driver2", "season"), "Qualifying->Race<-Qualifying"),
            SubQuestion("h2h_points", "Who scored more points in 2020, Gasly or Albon?",
                        ("driver", "driver2", "season"), "Result->Race->Season"),
        )),
    Intent(
        "race_circuit_facts", "Race and circuit facts",
        "Facts about ONE race or circuit: winner and podium, a driver's result in a race, "
        "how many races a circuit has hosted, and where a circuit is.",
        required=(("race",), ("circuit",)),
        optional=("driver",),
        sub_questions=(
            SubQuestion("race_podium", "Who won the 2019 German Grand Prix?",
                        ("race",), "Result->Race->Season, Result->Driver"),
            SubQuestion("driver_race_result", "Where did Russell finish at the 2022 Brazilian Grand Prix?",
                        ("driver", "race"), "Result->Race, Result->Driver, Result->Status"),
            SubQuestion("races_at_circuit", "How many Grands Prix have been held at Spa?",
                        ("circuit",), "Race->Circuit"),
            SubQuestion("circuit_location", "Where is the Interlagos circuit located?",
                        ("circuit",), "Circuit (+ Race->Circuit)"),
        )),
    Intent(
        "qualifying_grid", "Qualifying and grid",
        "Qualifying and starting grid: pole positions, Q3 appearances, the qualifying order "
        "of a race, and places gained or lost from grid to finish.",
        required=(("driver",), ("race",)),
        optional=("season", "circuit"),
        sub_questions=(
            SubQuestion("driver_poles", "How many poles did Verstappen take in 2023?",
                        ("driver", "season"), "Qualifying->Race->Season"),
            SubQuestion("driver_q3", "How many times did Albon reach Q3 in 2023?",
                        ("driver", "season"), "Qualifying->Race->Season"),
            SubQuestion("grid_gains", "Which driver gained the most places from the grid at Monza in 2021?",
                        ("race",), "Result->Race->Circuit"),
            SubQuestion("race_qualifying_order", "Who was on pole for the 2022 Monaco Grand Prix?",
                        ("race",), "Qualifying->Race"),
        )),
    Intent(
        "pit_stops", "Pit stops and strategy",
        "Pit-stop facts (2011 onwards): fastest stop in a race, how many times a driver "
        "pitted, average stops per race, most stops in a race.",
        required=(("race",), ("driver", "season")),
        optional=("driver",),
        sub_questions=(
            SubQuestion("race_fastest_stop", "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
                        ("race",), "PitStop->Race, PitStop->Driver"),
            SubQuestion("driver_stops_in_race", "How many times did Hamilton pit at the 2021 Abu Dhabi Grand Prix?",
                        ("driver", "race"), "PitStop->Race"),
            SubQuestion("driver_avg_stops", "On average, how many stops per race did Norris make in 2023?",
                        ("driver", "season"), "PitStop->Race->Season"),
            SubQuestion("race_most_stops", "Which driver made the most pit stops at the 2022 Canadian Grand Prix?",
                        ("race",), "PitStop->Race"),
        )),
    Intent(
        "season_history", "Season and history",
        "Whole-season facts: the Grand Prix points leader, the drivers or races in a season, "
        "and which drivers changed teams between two seasons.",
        required=(("season",), ("year_from", "year_to")),
        new_vs_m2=False,
        sub_questions=(
            SubQuestion("season_points_leader", "Who scored the most points in 2016?",
                        ("season",), "Result->Race->Season"),
            SubQuestion("season_drivers", "How many drivers raced in 2020?",
                        ("season",), "Result->Race->Season"),
            SubQuestion("team_changes", "Which drivers changed teams between 2020 and 2021?",
                        ("year_from", "year_to"), "Result->Race->Season, Result->Constructor"),
            SubQuestion("season_calendar", "How many races were there in 2021 and which was the first?",
                        ("season",), "Race->Season, Race->Circuit"),
        )),
    Intent(
        "fastest_laps", "Extra intent (our choice)",
        "Fastest race laps (about 2004 onwards): who set the fastest lap in a race, how many "
        "fastest laps a driver set, and lap records or leaders at a circuit.",
        required=(("race",), ("driver",), ("circuit",)),
        optional=("season",),
        sub_questions=(
            SubQuestion("race_fastest_lap", "Who set the fastest lap at the 2021 Italian Grand Prix?",
                        ("race",), "Result->Race, Result->Driver"),
            SubQuestion("driver_fastest_lap_count", "How many fastest laps did Hamilton get in 2019?",
                        ("driver", "season"), "Result->Race->Season"),
            SubQuestion("circuit_lap_record", "What is the fastest race lap ever recorded at Silverstone?",
                        ("circuit",), "Result->Race->Circuit"),
            SubQuestion("circuit_fastest_lap_leaders", "Which driver has the most fastest laps at Monza?",
                        ("circuit",), "Result->Race->Circuit, Result->Driver"),
        )),
    Intent(
        "podium_prediction", "Prediction path (Section 4)",
        "The user wants a PREDICTION of whether a driver will finish on the podium in a "
        "specific race, possibly giving a grid slot or qualifying position.",
        required=(("driver", "race"),),
        optional=("grid", "quali_pos"),
        sub_questions=(
            SubQuestion("predict_plain", "Predict Norris at the 2024 Miami Grand Prix.",
                        ("driver", "race"), "-> prediction view"),
            SubQuestion("predict_with_grid", "Will Leclerc make the podium at Monaco 2024 starting from P1?",
                        ("driver", "race", "grid"), "-> prediction view"),
            SubQuestion("predict_with_quali", "Hamilton qualified 5th for Silverstone 2023. Podium chances?",
                        ("driver", "race", "quali_pos"), "-> prediction view"),
            SubQuestion("predict_yes_no", "Can Piastri finish in the top three in Qatar 2023?",
                        ("driver", "race"), "-> prediction view"),
        )),
    Intent(
        "out_of_scope", "Refusal",
        "Anything the graph cannot answer: standings tables, sprints, lap times, tyres, "
        "weather, opinions, the future beyond the data, or topics outside Formula 1.",
        required=(),
        sub_questions=(
            SubQuestion("oos_standings", "What were the championship standings after round 5 of 2022?", (), "-"),
            SubQuestion("oos_not_in_graph", "What tyres did Verstappen use in Abu Dhabi 2021?", (), "-"),
            SubQuestion("oos_opinion", "Who is the greatest driver of all time?", (), "-"),
            SubQuestion("oos_non_f1", "Who won the 2022 football World Cup?", (), "-"),
        )),
)

INTENT_BY_LABEL = {i.label: i for i in INTENTS}
INTENT_LABELS = tuple(INTENT_BY_LABEL)

OUT_OF_SCOPE_MESSAGE = "I don't have the knowledge to answer that question."


def check_requirements():
    """Sanity checks for the Milestone 3 Section 2a rules."""
    assert len(INTENTS) >= 10, "need at least 10 intents"
    for i in INTENTS:
        assert len(i.sub_questions) >= 4, f"{i.label}: needs 4 different questions"
    assert sum(i.new_vs_m2 for i in INTENTS) >= 6, "need >= 6 intents new vs Milestone 2"
    multi_entity = [i.label for i in INTENTS
                    if any(len(alt) > 1 for alt in i.required)
                    or any(len(s.entities) > 1 for s in i.sub_questions)]
    assert len(multi_entity) >= 2, "need >= 2 multi-entity intents"
    return True


if __name__ == "__main__":
    check_requirements()
    for i in INTENTS:
        print(f"{i.label:24s} {len(i.sub_questions)} sub-questions  new_vs_M2={i.new_vs_m2}")
    print("All Section 2a checks passed.")
