"""A small F1 vocabulary used ONLY to answer "is this message about Formula 1 at all?".

Step 2 (intent classification) needs this so that a message with no F1 signal can be
marked out of scope by a RULE, not by similarity alone.
Step 3 (entity extraction) will build the full name gazetteer from the Neo4j graph.
Everything here is lower-case and accent-free (see intent_common.normalize).
"""

F1_TERMS = [
    "formula 1", "formula one", "f1", "grand prix", "grands prix", "gp", "race", "races",
    "raced", "racing", "driver", "drivers", "team", "teams", "teammate", "teammates",
    "constructor", "constructors", "circuit", "circuits", "track", "season", "seasons",
    "championship", "champion", "pole", "poles", "podium", "podiums", "qualifying",
    "qualified", "quali", "pit", "pitstop", "pit stop", "pit stops", "lap", "laps", "grid",
    "points", "win", "wins", "won", "victory", "victories", "dnf", "retired", "retirement",
    "reliability", "reliable", "q1", "q2", "q3", "paddock", "lights out",
]

DRIVERS = [
    # 2010s-2020s grid
    "hamilton", "verstappen", "leclerc", "norris", "sainz", "russell", "perez", "alonso",
    "ocon", "gasly", "piastri", "stroll", "albon", "tsunoda", "bottas", "zhou", "magnussen",
    "hulkenberg", "ricciardo", "sargeant", "lawson", "bearman", "colapinto", "doohan",
    "de vries", "vettel", "raikkonen", "schumacher", "latifi", "mazepin", "giovinazzi",
    "kvyat", "grosjean", "kubica", "ericsson", "hartley", "vandoorne", "wehrlein", "palmer",
    "button", "massa", "rosberg", "webber", "maldonado", "kobayashi", "di resta", "sutil",
    "petrov", "kovalainen", "trulli", "glock", "senna", "bianchi", "chilton", "nasr",
    "stevens", "merhi", "rossi", "haryanto", "gutierrez", "vergne", "buemi", "alguersuari",
    "aitken", "fittipaldi", "de la rosa", "heidfeld", "barrichello", "fisichella",
    # legends
    "prost", "lauda", "piquet", "mansell", "fangio", "clark", "stewart", "villeneuve",
    "hill", "hakkinen", "coulthard", "montoya", "alesi", "berger", "brabham", "moss",
    "ascari", "fittipaldi", "hunt", "andretti", "jones", "rindt", "surtees", "irvine",
    # common forenames
    "lewis", "max", "charles", "lando", "carlos", "george", "sergio", "checo", "fernando",
    "oscar", "lance", "alex", "yuki", "valtteri", "kevin", "nico", "daniel", "sebastian",
    "kimi", "michael", "mick", "ayrton", "jenson", "felipe", "esteban", "pierre", "logan",
    "guanyu", "nyck", "oliver", "franco", "liam", "jack", "romain", "antonio",
]

CONSTRUCTORS = [
    "mercedes", "mercedes amg", "ferrari", "scuderia", "red bull", "redbull", "mclaren",
    "williams", "alpine", "renault", "aston martin", "haas", "sauber", "kick sauber",
    "alfa romeo", "alphatauri", "alpha tauri", "toro rosso", "racing point", "force india",
    "lotus", "brawn", "toyota", "jordan", "minardi", "benetton", "tyrrell", "bmw sauber",
    "honda", "jaguar", "caterham", "marussia", "manor", "virgin", "hrt", "rb",
    "visa cash app", "spyker", "super aguri", "stewart grand prix", "arrows", "prost grand prix",
]

CIRCUITS = [
    "silverstone", "monza", "monaco", "monte carlo", "spa", "spa-francorchamps", "interlagos",
    "suzuka", "imola", "zandvoort", "hungaroring", "budapest", "barcelona", "catalunya",
    "baku", "jeddah", "bahrain", "sakhir", "melbourne", "albert park", "montreal",
    "red bull ring", "spielberg", "hockenheim", "hockenheimring", "nurburgring",
    "paul ricard", "magny-cours", "magny cours", "sochi", "shanghai", "sepang", "singapore",
    "marina bay", "yas marina", "abu dhabi", "austin", "cota", "circuit of the americas",
    "mexico", "mexico city", "sao paulo", "brazil", "las vegas", "miami", "qatar", "lusail",
    "portimao", "istanbul", "mugello", "detroit", "indianapolis", "estoril", "adelaide",
    "kyalami", "valencia", "yeongam", "buddh", "losail", "fuji", "aida", "jerez",
    "brands hatch", "zolder", "watkins glen", "long beach", "phoenix", "dijon", "anderstorp",
    # Grand Prix adjectives / countries
    "british", "italian", "german", "belgian", "japanese", "hungarian", "spanish", "dutch",
    "austrian", "canadian", "french", "australian", "saudi", "saudi arabian", "azerbaijan",
    "chinese", "malaysian", "russian", "turkish", "portuguese", "emilia romagna",
    "tuscan", "eifel", "styrian", "united states", "mexican", "brazilian",
    "emirates", "korean", "indian", "european", "pacific", "san marino", "luxembourg",
]

# Things that are clearly NOT Formula 1. Used by the explicit out-of-scope rule.
NON_F1_TERMS = [
    "football", "soccer", "world cup", "fifa", "uefa", "premier league", "champions league",
    "nba", "nfl", "basketball", "tennis", "cricket", "golf", "baseball", "hockey", "rugby",
    "motogp", "nascar", "indycar", "formula e", "formula 2", "f2", "wec", "le mans",
    "recipe", "cook", "bake", "movie", "film", "song", "music", "album", "stock", "stocks",
    "bitcoin", "crypto", "capital of", "president", "election", "homework", "python code",
    "translate", "joke", "poem", "messi", "ronaldo", "lebron", "taylor swift",
]
