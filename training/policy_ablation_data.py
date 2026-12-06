"""Prepare the frozen Glub/Neptune corpus for the Bis policy experiment."""
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np

from policy_rating_proxies import rating_proxy


# Compatible with the frozen Glub 6.1 and Neptune 7.2 prepared arrays.
RECORD = np.dtype([("position", "u1", (54,)), ("key", "S54"), ("phase", "u1"),
                   ("policy", "<u2"), ("value", "u1"), ("game", "<u4"),
                   ("validation", "u1")])
CONTEXT = np.dtype([("active_worker", "i1"), ("movement_origin", "i1"),
                    ("previous_build", "i1"), ("prometheus_prebuilt", "u1")])
ROW = np.dtype(RECORD.descr + [("turn_context", CONTEXT)])
GOD_CODES = "0123456789AH"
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


def ladder_weights(ladder_path):
    ladder = read_json(ladder_path)
    scores = {}
    by_god = defaultdict(list)
    for row in ladder["aspects"]:
        if row["status"] != "rated" or row["elo"] is None:
            continue
        engine = canonical_engine(row["engine"])
        god = GOD_CODES[row["god_id"]]
        elo = float(row["elo"])
        if not np.isfinite(elo) or ((engine, god) in scores and scores[engine, god] != elo):
            raise ValueError(f"Inconsistent Elo for {engine}, {row['god']}")
        scores[engine, god] = elo
        by_god[god].append(elo)
    if set(by_god) != set(GOD_CODES):
        raise ValueError("Expected a ladder with rated aspects for all twelve gods")
    centers = {god: float(np.median(values)) for god, values in by_god.items()}
    weights = {(engine, god): float(np.clip(1 + (elo - centers[god]) / WEIGHT_SPAN, WEIGHT_MIN, WEIGHT_MAX))
               for (engine, god), elo in scores.items()}
    return weights, centers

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


def old_pairs(corpus):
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
                yield int(source["game"][start]), game["engines"], game["position"][51:53]
        if end != len(source):
            raise ValueError(f"Original Glub replay metadata is incomplete in {corpus}")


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
        yield index, pair, row["position"][51:53]


def fresh_pairs(directory, digest):
    with checked(directory / "games.jsonl", digest).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            yield row["game"], row["engines"], row["position"][51:53]


def lookup_table(pairs, ratings):
    by_game = {game: (engines, gods) for game, engines, gods in pairs}
    weights = np.full((max(by_game) + 1, 2), np.nan, dtype=np.float32)
    missing, proxied = {}, {}
    resolved = {}
    for game_id, (engines, gods) in by_game.items():
        for side, (name, god) in enumerate(zip(engines, gods, strict=True)):
            key = canonical_engine(name), god
            weight = ratings.get(key)
            if weight is None:
                if key not in resolved:
                    resolved[key] = rating_proxy(*key, ratings)
                proxy = resolved[key]
                if proxy is None:
                    missing[game_id * 2 + side] = key
                else:
                    weight = ratings[proxy[0], god]
                    proxied[game_id * 2 + side] = (*key, *proxy)
            weights[game_id, side] = weight if weight is not None else 1.0
    return weights, missing, proxied

def exclude_validation(train, keys):
    keep = np.empty(len(train), dtype=bool)
    for start in range(0, len(train), 100_000):
        block = train[start:start + 100_000]
        where = np.searchsorted(keys, block["key"])
        where = np.minimum(where, len(keys) - 1)
        keep[start:start + len(block)] = keys[where] != block["key"]
    return np.flatnonzero(keep)


def training_split(train, validation, output, ratings, pairs):
    keys = np.unique(np.concatenate([rows["key"] for rows in validation]))
    counts, all_weights, segments = [], [], []
    missing_aspects, proxy_aspects = Counter(), Counter()
    for rows, game_pairs in zip(train, pairs, strict=True):
        keep = exclude_validation(rows[::8], keys)
        table, missing, proxied = lookup_table(game_pairs, ratings)
        selected = np.empty(len(keep), dtype=np.float32)
        side_counts = np.zeros(table.size, dtype=np.int64)
        for begin in range(0, len(keep), 100_000):
            block = rows[8 * keep[begin:begin + 100_000]]
            sides = block["position"][:, 50] == ord("1")
            participants = block["game"] * 2 + sides
            values = table.ravel()[participants]
            if not np.isfinite(values).all():
                raise ValueError("Training rows could not be matched to their replay participants")
            selected[begin:begin + len(values)] = values
            side_counts += np.bincount(participants, minlength=table.size)
        for i, key in missing.items():
            missing_aspects[key] += int(side_counts[i])
        for i, key in proxied.items():
            proxy_aspects[key] += int(side_counts[i])
        counts.append({"before_purge": len(rows) // 8, "after_purge": len(keep)})
        all_weights.append(selected)
        segments.append(keep)
    policy_weights = np.concatenate(all_weights)
    raw_mean = float(np.mean(policy_weights, dtype=np.float64))
    policy_weights /= raw_mean
    if np.ptp(policy_weights) == 0:
        raise ValueError("The ladder did not produce any weight variation")

    np.savez(output / "split.npz", weights=policy_weights,
             **{f"segment_{i}": keep for i, keep in enumerate(segments)})
    rated_engines = {engine for engine, _ in ratings}
    missing_by_engine = Counter()
    for (engine, _), count in missing_aspects.items():
        if count and engine not in rated_engines:
            missing_by_engine[engine] += count
    total_unrated = sum(missing_aspects.values())
    total_proxied = sum(proxy_aspects.values())
    write_json(output / "rating-proxies.json", {
        "policy_rows_with_proxy": total_proxied,
        "mappings": [{"engine": e, "god_code": g, "counterpart": p, "basis": b, "rows": n}
                     for (e, g, p, b), n in proxy_aspects.most_common() if n],
    })
    write_json(output / "rating-coverage.json", {
        "train_policy_rows": len(policy_weights), "unrated_aspect_rows": total_unrated,
        "engines_with_no_rated_aspects": dict(missing_by_engine.most_common()),
        "missing_aspects": [{"engine": e, "god_code": g, "rows": n}
                            for (e, g), n in missing_aspects.most_common() if n],
    })
    return {
        "rows": len(policy_weights), "segments": counts,
        "validation_rows": sum(map(len, validation)), "validation_d4_classes": len(keys),
        "train_validation_d4_overlap": 0,
        "direct_rating_policy_row_fraction": 1 - (total_unrated + total_proxied) / len(policy_weights),
        "proxy_rating_policy_row_fraction": total_proxied / len(policy_weights),
        "rated_policy_row_fraction": 1 - total_unrated / len(policy_weights),
        "weight_span_elo": WEIGHT_SPAN,
        "weight_clip_before_normalization": [WEIGHT_MIN, WEIGHT_MAX],
        "unrated_weight_before_normalization": 1.0,
        "weight_normalizer": raw_mean, "weight_range": [float(policy_weights.min()), float(policy_weights.max())],
        "effective_sample_fraction": float(policy_weights.sum(dtype=np.float64) ** 2
                                           / (len(policy_weights) * np.dot(policy_weights, policy_weights))),
    }

def load_rows(old_glub, scratch, fresh, verify=False):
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
    fresh_manifest = read_json(fresh / "manifest.json")
    inputs.update({fresh / name: fresh_manifest["files"][name] for name in ("train.npy", "validation.npy")})
    old_rows, new_train, new_val, fresh_train, fresh_val = [
        np.load(checked(path, expected) if verify else path, mmap_mode="r")
        for path, expected in inputs.items()
    ]
    n_old_train = old_manifest["recipe"]["train_examples_per_epoch"]
    train = old_rows[:n_old_train], new_train, fresh_train
    val = old_rows[n_old_train:], new_val, fresh_val
    if (any(rows.dtype != ROW for rows in (*train, *val))
            or tuple(map(len, val)) != (old_manifest["recipe"]["validation_samples"],
                                       recent_manifest["validation_rows"], fresh_manifest["validation_rows"])
            or len(new_train) != recent_manifest["train_views"]
            or len(fresh_train) != fresh_manifest["train_views"]
            or any(len(rows) % 8 for rows in train)):
        raise ValueError("Unexpected prepared array layout")
    return train, val, {str(path): digest for path, digest in inputs.items()}


def prepare(old_glub, scratch, fresh, mediator, ratings_path, output, source_commit):
    train, val, hashes = load_rows(old_glub, scratch, fresh, verify=True)
    corpus = old_glub / "data/glub-61-corpus"
    context = read_json(old_glub / "data/glub-61-context/dataset.json")
    for name in ("samples.bin", "accepted-games.jsonl"):
        path = corpus / name
        hashes[str(path)] = context["source_sha256"][name]
        checked(path, hashes[str(path)])
    ratings_sha = sha256(ratings_path)
    ratings, centers = ladder_weights(ratings_path)
    fresh_manifest = read_json(fresh / "manifest.json")
    pairs = (old_pairs(corpus), new_pairs(scratch, mediator), fresh_pairs(fresh, fresh_manifest["files"]["games.jsonl"]))
    summary = training_split(train, val, output, ratings, pairs)
    manifest = {
        **summary, "source_commit": source_commit, "fresh_replay_manifest": fresh_manifest,
        "inputs_sha256": hashes, "ladder": str(ratings_path), "ladder_sha256": ratings_sha,
        "god_median_elo": centers,
        "weight_basis": "Mover or closest counterpart's aspect Elo minus median rated Elo for the same god",
        "proxy_map_sha256": sha256(output / "rating-proxies.json"),
        "split_sha256": sha256(output / "split.npz"),
    }
    write_json(output / "data-manifest.json", manifest)
    return manifest
