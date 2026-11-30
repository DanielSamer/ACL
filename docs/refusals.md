# Which questions are refused (for the README)

The assistant answers only from the Milestone 2 knowledge graph. A question is **refused** with
*"I don't have the knowledge to answer that question."* (no retrieval trace, entity cache unchanged)
when a **rule** says the graph cannot answer it. Following the PDF (1.a), embedding similarity is never
the only reason for a refusal.

| Kind of question | Example | Why it is refused | Source |
|---|---|---|---|
| Not about Formula 1 | "Who won the 2022 World Cup?", "Give me a pasta recipe" | Outside the domain | PDF Section 5 |
| Other motorsport | "Who won Le Mans?", "MotoGP champion 2020?" | Graph holds F1 only | Our judgement |
| Championship standings | "Standings after round 5 of 2022?" | `driver_standings` / `constructor_standings` are not in the KG | Milestone 2 PDF |
| Sprint races | "Who won the sprint in Brazil 2022?" | `sprint_results` is not in the KG; points are Grand Prix only | Milestone 2 PDF |
| Lap-by-lap data | "Leclerc's time on lap 20?", "Who led the most laps?" | `lap_times` is not in the KG | Milestone 2 PDF |
| Tyres, weather | "Which tyres did Ferrari use?", "Was it raining?" | In none of the 14 dataset tables | Milestone 1 dataset |
| Money, business | "How much does Verstappen earn?", "Ferrari's budget?" | In none of the dataset tables | Milestone 1 dataset |
| Race events | overtakes, safety cars, red flags, penalties, DRS, upgrades, a car's top speed | In none of the dataset tables | Milestone 1 dataset |
| Biography | "Where was Hamilton born?", "How old is Alonso?" | Stored, but none of our question types answers it | Our design (10 intents) |
| Opinions, personal life | "Who is the greatest driver ever?", "Is Hamilton married?" | The graph holds facts, not opinions | Our judgement |
| Other F1 topics the graph cannot answer | history, car design, regulations, owners, fans | Option C: no answerable word **and** not similar to any supported question | PDF 2.a + 1.a |

**Not refused, but asked to rephrase:** unclear questions (the best intent is too close to the second,
or the score is below the minimum).

**Not refused, but "no data":** understood questions whose query returns no rows, e.g. pit stops before
2011 (PDF 2.b, Step 4).
