"""Prepare the frozen Glub/Neptune corpus for the Bis policy experiment."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np


# Compatible with the frozen Glub 6.1 and Neptune 7.2 prepared arrays.
RECORD = np.dtype([("position", "u1", (54,)), ("key", "S54"), ("phase", "u1"),
                   ("policy", "<u2"), ("value", "u1"), ("game", "<u4"),
                   ("validation", "u1")])
CONTEXT = np.dtype([("active_worker", "i1"), ("movement_origin", "i1"),
                    ("previous_build", "i1"), ("prometheus_prebuilt", "u1")])
ROW = np.dtype(RECORD.descr + [("turn_context", CONTEXT)])
WEIGHT_CENTER = 1750.0
WEIGHT_SPAN = 1000.0
WEIGHT_MIN, WEIGHT_MAX = 0.5, 1.5


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def canonical_engine(name):
    # Same historical Blitz alias as the research project's engine_names.py.
    return re.sub(r"(?<=Paladini_)12(?=\.[\d.]+_Blitz(?:\b|_))", "11", name)


def engine_weights(ratings_path):
    with ratings_path.open(encoding="utf-8", newline="") as stream:
        ratings = {}
        for row in csv.DictReader(stream):
            if row["engine_average_elo"] and row["rated_gods"] == "10":
                name = canonical_engine(row["engine"])
                elo = float(row["engine_average_elo"])
                if not np.isfinite(elo) or (name in ratings and ratings[name] != elo):
                    raise ValueError(f"Inconsistent Elo for {name}")
                ratings[name] = elo
    if not ratings:
        raise ValueError("No finite published engine-average Elo values")
    return {name: float(np.clip(1 + (elo - WEIGHT_CENTER) / WEIGHT_SPAN, WEIGHT_MIN, WEIGHT_MAX))
            for name, elo in ratings.items()}


def pairs_from_postgres(ids, mediator):
    from dotenv import dotenv_values
    from sqlalchemy import create_engine, text

    database = create_engine(
        dotenv_values(mediator / ".env")["DATABASE_URL"],
        connect_args={"options": "-c default_transaction_read_only=on", "connect_timeout": 5},
    )
    query = text("""
        SELECT p.match_id, p.side, e.engine_name
        FROM tb_match_participants p JOIN tb_engines e USING (engine_id)
        WHERE p.match_id = ANY(:ids)
    """)
    pairs = {}
    with database.connect() as connection:
        for match_id, gray, engine in connection.execute(query, {"ids": sorted(ids)}):
            pairs.setdefault(match_id, [None, None])[0 if gray else 1] = engine
    if pairs.keys() != ids or any(None in pair for pair in pairs.values()):
        raise ValueError("A frozen PostgreSQL replay is missing participants")
    return pairs


def old_pairs(corpus, folder):
    source = np.memmap(corpus / "samples.bin", dtype=RECORD, mode="r")
    with (corpus / "accepted-games.jsonl").open(encoding="utf-8") as stream:
        end = 0
        for line in stream:
            game = json.loads(line)
            start, count = game["row_start"], game["row_count"]
            if start != end:
                raise ValueError("Original Glub row offsets are not contiguous")
            end = start + count
            if count:
                yield int(source["game"][start]), game["engines"]
        if end != len(source):
            raise ValueError(f"Original Glub replay metadata is incomplete in {folder}")


def new_pairs(scratch, mediator):
    manifest = read_json(scratch / "data/scratch-rows/manifest.json")
    records = []
    for filename, digest in manifest["logs"].items():
        path = checked(scratch / filename, digest)
        with path.open(encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    missing = {row["match_id"] for row in records if "gray_engine" not in row and "gray" not in row}
    db_pairs = pairs_from_postgres(missing, mediator)
    # prepare_newgods assigned the ordinal before skipping duplicates and rejected games.
    for index, row in enumerate(records, 1):
        if "gray_engine" in row:
            pair = row["gray_engine"], row["blue_engine"]
        elif "gray" in row:
            pair = row["gray"], row["blue"]
        else:
            pair = db_pairs[row["match_id"]]
        yield index, pair


def lookup_table(pairs, ratings):
    by_game = dict(pairs)
    weights = np.full((max(by_game) + 1, 2), np.nan, dtype=np.float32)
    rated = np.zeros(weights.shape, dtype=bool)
    for game_id, engines in by_game.items():
        names = [canonical_engine(engine) for engine in engines]
        weights[game_id] = [ratings.get(engine, 1.0) for engine in names]
        rated[game_id] = [engine in ratings for engine in names]
    return weights, rated


def exclude_validation(train, keys):
    keep = np.empty(len(train), dtype=bool)
    for start in range(0, len(train), 100_000):
        block = train[start:start + 100_000]
        where = np.searchsorted(keys, block["key"])
        where = np.minimum(where, len(keys) - 1)
        keep[start:start + len(block)] = keys[where] != block["key"]
    return np.flatnonzero(keep)


def raw_weights(rows, tables):
    weights, rated = tables
    game = rows["game"]
    side = (rows["position"][:, 50] == ord("1")).astype(np.intp)
    selected = weights[game, side]
    if not np.isfinite(selected).all():
        raise ValueError("Training rows could not be matched to their replay participants")
    return selected, rated[game, side]


def training_split(old, new, validation, output, ratings, pairs):
    keys = np.unique(validation["key"])
    counts = []
    all_weights, rated_count, segments = [], 0, []
    for rows, game_pairs in zip((old, new), pairs, strict=True):
        keep = exclude_validation(rows[::8], keys)
        tables = lookup_table(game_pairs, ratings)
        selected = np.empty(len(keep), dtype=np.float32)
        for begin in range(0, len(keep), 100_000):
            block_indices = keep[begin:begin + 100_000]
            values, rated = raw_weights(rows[8 * block_indices], tables)
            selected[begin:begin + len(values)] = values
            rated_count += int(rated.sum())
        counts.append({"before_purge": len(rows) // 8, "after_purge": len(keep)})
        all_weights.append(selected)
        segments.append((rows, keep))
    policy_weights = np.concatenate(all_weights)
    raw_mean = float(np.mean(policy_weights, dtype=np.float64))
    policy_weights /= raw_mean

    # Store the eight verified views together in the source arrays. The compact index
    # maps each row back to its group, so every epoch can pick a different view.
    old_keep, new_keep = (keep for _, keep in segments)
    np.savez(output / "split.npz", old=old_keep, new=new_keep, weights=policy_weights)
    return {
        "rows": len(policy_weights), "segments": counts,
        "validation_rows": len(validation), "validation_d4_classes": len(keys),
        "train_validation_d4_overlap": 0,
        "rated_policy_row_fraction": rated_count / len(policy_weights),
        "weight_center_elo": WEIGHT_CENTER, "weight_span_elo": WEIGHT_SPAN,
        "weight_clip_before_normalization": [WEIGHT_MIN, WEIGHT_MAX],
        "unrated_weight_before_normalization": 1.0,
        "weight_normalizer": raw_mean, "weight_range": [float(policy_weights.min()), float(policy_weights.max())],
        "effective_sample_fraction": float(policy_weights.sum(dtype=np.float64) ** 2
                                           / (len(policy_weights) * np.dot(policy_weights, policy_weights))),
    }


def load_rows(old_glub, scratch, verify=False):
    old_run = old_glub / "data/glub-61-run"
    old_manifest = read_json(old_run / "prepared-data.json")
    scratch_rows = scratch / "data/scratch-rows"
    recent_manifest = read_json(scratch_rows / "manifest.json")
    recent_files = recent_manifest["files"]
    inputs = {
        old_run / "glub-rows.npy": old_manifest["rows_sha256"],
        scratch_rows / "train.npy": recent_files["train.npy"],
        scratch_rows / "validation.npy": recent_files["validation.npy"],
    }
    old_rows, new_train, new_val = [
        np.load(checked(path, expected) if verify else path, mmap_mode="r")
        for path, expected in inputs.items()
    ]
    n_old_train = old_manifest["recipe"]["train_examples_per_epoch"]
    old_train, old_val = old_rows[:n_old_train], old_rows[n_old_train:]
    if (any(rows.dtype != ROW for rows in (old_rows, new_train, new_val))
            or len(old_val) != old_manifest["recipe"]["validation_samples"]
            or len(new_train) != recent_manifest["train_views"]
            or len(new_val) != recent_manifest["validation_rows"]
            or len(old_train) % 8 or len(new_train) % 8):
        raise ValueError("Unexpected frozen Glub/Neptune array layout")
    return old_train, new_train, old_val, new_val, {str(path): digest for path, digest in inputs.items()}


def prepare(old_glub, scratch, mediator, ratings_path, output, source_commit):
    old, new, old_val, new_val, hashes = load_rows(old_glub, scratch, verify=True)
    corpus = old_glub / "data/glub-61-corpus"
    context = read_json(old_glub / "data/glub-61-context/dataset.json")
    for name in ("samples.bin", "accepted-games.jsonl"):
        path = corpus / name
        hashes[str(path)] = context["source_sha256"][name]
        checked(path, hashes[str(path)])
    ratings_sha = sha256(ratings_path)
    ratings = engine_weights(ratings_path)
    validation = np.concatenate((old_val, new_val))
    summary = training_split(old, new, validation, output, ratings,
                             (old_pairs(corpus, old_glub), new_pairs(scratch, mediator)))
    manifest = {
        **summary, "source_commit": source_commit,
        "inputs_sha256": hashes, "ratings_csv": str(ratings_path), "ratings_sha256": ratings_sha,
        "split_sha256": sha256(output / "split.npz"),
    }
    write_json(output / "data-manifest.json", manifest)
    return manifest
