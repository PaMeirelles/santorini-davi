"""Rating-only fallback for unrated aspects in the policy-head experiment."""
import re


# Same build under an archived name, or a setting equivalent to the base build.
EXACT = {
    "Paladini_11.0.0_Blitz_Debug.1": ("Paladini_11.0.0_Blitz_D", "Blitz_D build manifest former_names"),
    "Paladini_9.2_Prophet_v2": ("Paladini_9.2.4_Prophet", "Prophet 9.2.4 build manifest former_names"),
    "Paladini_16.0.0_Gambit_wc0": ("Paladini_15.0.1_Kimura", "Gambit evaluator at lambda 0 is Kimura"),
    "Paladini_16.0.0_Gambit_wc0.15": ("Paladini_16.0.0_Gambit", "Released Gambit default lambda is 0.15"),
    "Paladini_17.0.0_Fury_m0": ("Paladini_16.0.0_Gambit", "Fury release commit ce7af24 establishes that multiplier 0 reproduces Gambit"),
    "Paladini_17.0.0_Fury_m200p1.15": ("Paladini_17.0.0_Fury", "Released Fury defaults to 200 and 1.15"),
    "Paladini_13.0.4_Dusk": ("Paladini_13.0.0_Dusk", "Dusk node-budget build manifest baseline"),
    "Paladini_12.0.1_Spires_A100": ("Paladini_12.0.1_Spires", "Archived name for the released aspiration-half-width 100 configuration"),
    "Paladini_10.0.2_Strange": ("Paladini_9.2.4_Prophet", "Strange clock experiment reverted to Prophet 9.2; diff against 4671f29 is small"),
    "Solar_NoNull": ("Paladini_15.0.1_Kimura", "Solar_NoNull was renamed Kimura 15.0.0; 15.0.1 is its rated successor"),
    "Davi_6.1.1_Glub": ("Davi_6.1.0_Glub", "Same weights and original-god encoding per Glub 6.1.1 manifest"),
    "Davi_7.0.1_Neptune": ("Davi_7.0.0_Neptune", "Same network with new-god rules patch per Neptune 7.0.1 manifest"),
}

# Prefixes identify the separately recorded parameter studies. Their rated
# counterparts come from the owning Git lineage or the packaged study metadata.
STUDIES = {
    "Paladini_17.0.0_Risky_": ("Paladini_16.0.0_Gambit", "Risky search tuning starts at Gambit df95b46"),
    "Paladini_17.0.0_Banshee_": ("Paladini_16.0.0_Gambit", "Banshee per-god eval tuning starts at Gambit df95b46"),
    "Paladini_18.0.0_Enchant_": ("Paladini_17.0.0_Fury", "Enchant Hermes-evaluation grid starts at Fury e9256aa"),
    "Paladini_17.0.0_Fury_": ("Paladini_17.0.0_Fury", "Fury Pan term and clock tuning relatives"),
    "Paladini_16.0.0_Epic_": ("Paladini_15.0.1_Kimura", "Epic centrality study starts from Cube/Kimura"),
    "Epic_SPSA": ("Paladini_15.0.1_Kimura", "Epic centrality study archived side labels"),
    "Light_nh": ("Paladini_15.0.1_Kimura", "Light's archived opponent-support grid starts from Cube/Kimura"),
    "Paladini_16.0.0_Light_": ("Paladini_15.0.1_Kimura", "Light's opponent-support grid starts from Cube/Kimura"),
    "Solar_Null": ("Paladini_14.0.0_Solar", "Solar null-move study baseline"),
    "Davi_7.0.0_Empress_": ("Davi_7.2.0_Neptune", "Empress study base network and search manifest"),
    "Davi_7.0.0_Meteor_": ("Davi_6.3.0_Glub", "Meteor study base network and search manifest"),
    "Tuning_Moth_": ("Fitos_9.4_Moth", "Archived Moth tuning family; latest rated Moth as family proxy"),
}

VERSION = re.compile(r"(Paladini|Davi|Fitos)_(\d+(?:\.\d+)*)_([A-Za-z]+)$")
ROUTE_TUNING = re.compile(r"Davi_5\.1\.\d+_RouteTuning$")


def parse_version(label):
    match = VERSION.fullmatch(label)
    if match is None:
        return None
    author, version, family = match.groups()
    digits = tuple(map(int, version.split(".")))
    return author, family, digits + (0,) * (3 - len(digits))


def closest_line_build(engine, god, ratings):
    origin = parse_version(engine)
    if origin is None:
        return None
    author, family, version = origin
    same_line = []
    for rated, rated_god in ratings:
        if rated_god != god:
            continue
        parsed = parse_version(rated)
        if parsed is None or parsed[:2] != (author, family):
            continue
        other = parsed[2]
        if other[0] != version[0]:
            continue
        difference = tuple(abs(a - b) for a, b in zip(version, other, strict=True))
        same_line.append((difference, other, rated))
    if same_line:
        return min(same_line)[2], "Nearest rated version in the same author, family and major version"
    return None


def rating_proxy(engine, god, ratings):
    if engine in EXACT:
        counterpart = EXACT[engine]
    elif ROUTE_TUNING.fullmatch(engine):
        counterpart = "Davi_5.1.0_Route", "Route batch-cap tuning used the release search line (9283b94/d847a53)"
    else:
        counterpart = next((entry for prefix, entry in STUDIES.items() if engine.startswith(prefix)), None)
    if counterpart is not None and (counterpart[0], god) in ratings:
        return counterpart
    # Apply a straightforward version fallback to unlabelled versions within
    # the same line. Never fall back across gods or silently infer a study's base.
    return closest_line_build(engine, god, ratings) if counterpart is None else None
