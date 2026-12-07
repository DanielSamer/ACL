# Step 7 – Streamlit app (PDF Section 5)

Run: `.venv/Scripts/streamlit run app/streamlit_app.py`. You need `config.txt` for Neo4j and
`.env` with `GROQ_API_KEY`.

| File | Role |
|---|---|
| `app/streamlit_app.py` | Entry point: the sidebar (view switch, Model A / Model B, entity cache, new conversation) |
| `app/chat_view.py` | Chat view |
| `app/graph_view.py` | Subgraph for graphical results: drawing, node and edge tables, statements |
| `app/prediction_view.py` | Prediction view (see `docs/prediction.md`) |

## Chat view
1. **History:** every turn stays in one thread, including clarifying questions such as
   "'Schumacher' matches more than one driver…" followed by "Michael".
2. **Two models:** the user picks Model A and Model B in the sidebar. Both answer the same
   question from the same retrieved rows, side by side, each labelled with its model id.
   If the key is missing or a call fails, that column shows the direct reading of the results,
   and the error appears only as "API connection error".
3. **Retrieval trace:** an expander under each in-domain answer shows:
   * the intent and its reason
   * the entities, with their source (message or cache)
   * the cache after the turn
   * the template, the Cypher and its parameters
   * the raw rows
   * for graphical templates, the subgraph in four tabs:
     * **Drawing:** Graphviz
     * **Nodes:** id, label, name, properties
     * **Edges:** source, relationship, target
     * **Statements:** the patterns, such as `(Result)-[:BY_DRIVER]->(Driver)`, and one line per
       edge with the names
   * for non-graphical templates (counts, averages), just the values
4. **Refusals:** out-of-scope and rephrase replies have no trace.
5. **Entity cache:** it is always visible in the sidebar, and each trace keeps the snapshot of
   its own turn.
6. **Predictions:** a prediction question switches to the prediction view with the extracted
   values filled in.

## How the subgraph is built
`graph_view.SPECS` maps each graphical template's columns to nodes. The Result, Qualifying or
PitStop node of each row is joined to its Driver, Race, Constructor, Circuit, Status or Season
node. The relationships are the Milestone 2 ones, in their stored direction. Nodes with the same
label and name are merged, so a podium of three has one Race node.

Aggregated templates, such as season points leaders, get one Result node per row. That node
stands for the results behind the count.
