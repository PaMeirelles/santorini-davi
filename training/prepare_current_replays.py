"""Add current replay data to the historical Glub/Neptune training archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
from dotenv import dotenv_values
from sqlalchemy import create_engine, text

from bis_replays import game_rows, orient, split_key
from paths import MEDIATOR, REPO
from policy_ablation_data import checked, read_json, sha256, write_json


QUERY = """
    SELECT m.match_id, m.full_starting_pos, m.starting_pos::text AS packed,
           m.moves_text, m.winner_side, m.result_type,
           eg.engine_name AS gray_engine, eb.engine_name AS blue_engine,
           gg.god_name AS gray_god, gb.god_name AS blue_god
    FROM tb_matches m
    JOIN tb_match_participants g ON g.match_id = m.match_id AND g.side
    JOIN tb_match_participants b ON b.match_id = m.match_id AND NOT b.side
    JOIN tb_engines eg ON eg.engine_id = g.engine_id
    JOIN tb_engines eb ON eb.engine_id = b.engine_id
    JOIN tb_gods gg ON gg.god_id = g.god_id
    JOIN tb_gods gb ON gb.god_id = b.god_id
    WHERE length(m.moves_text) > 0
    ORDER BY m.match_id
"""


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def split_for(board_key):
    digest = hashlib.sha256(("newgods:" + board_key).encode()).digest()
    return int(int.from_bytes(digest[:8], "big") % 1000 < 150)


def replay_fingerprint(position, moves, engines):
    return hashlib.sha256((position + "|" + " ".join(moves) + "|" + "|".join(engines)).encode()).hexdigest()


def existing_games(old_glub, scratch):
    corpus = old_glub / "data/glub-61-corpus"
    old = read_json(old_glub / "data/glub-61-context/dataset.json")
    accepted = checked(corpus / "accepted-games.jsonl", old["source_sha256"]["accepted-games.jsonl"])
    splits, fingerprints, covered = {}, set(), set()
    for row in read_lines(accepted):
        splits[row["starting_symmetry_key"]] = int(row["validation"])
        fingerprints.add(row["replay_sha256"])
        if row["source"] == "postgres":
            covered.add(row["id"])
    # Skip older exact replays already inspected by the first preparation. Recheck
    # any older lossless text restored in the database since its raw snapshot.
    for row in read_lines(corpus / "raw/postgres.jsonl"):
        if row["text_moves"]:
            covered.add(row["match_id"])
    paths = read_json(scratch / "data/scratch-rows/manifest.json")["logs"]
    historical_moves = set()
    for filename, sha in paths.items():
        for row in read_lines(checked(scratch / filename, sha)):
            if "match_id" in row:
                covered.add(row["match_id"])
            board = row["position"]
            key = split_key(board)
            splits.setdefault(key, split_for(key))
            historical_moves.add((board, tuple(row["moves"])))
    return splits, fingerprints, historical_moves, covered


def database_rows(tracked_ids, snapshot):
    sys.path.insert(0, str(MEDIATOR))
    from database.postgres.postgres_interface import reconstruct_position_str

    engine = create_engine(
        dotenv_values(MEDIATOR / ".env")["DATABASE_URL"],
        connect_args={"options": "-c default_transaction_read_only=on", "connect_timeout": 5},
    )
    with engine.connect() as connection:
        connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        snapshot["max_postgres_match_id"] = connection.execute(text("SELECT max(match_id) FROM tb_matches")).scalar_one()
        for row in connection.execution_options(yield_per=2048).execute(text(QUERY)):
            if row.match_id in tracked_ids or row.winner_side is None or row.result_type not in ("N", "T", "I"):
                continue
            tracked_ids.add(row.match_id)
            board = row.full_starting_pos or reconstruct_position_str(row.packed, row.gray_god, row.blue_god)
            yield {"source": "postgres", "match_id": row.match_id, "position": board,
                   "engines": [row.gray_engine, row.blue_engine], "moves": row.moves_text.splitlines(),
                   "winner": 1 if row.winner_side else -1, "result_type": row.result_type}


def local_rows(logs, tracked_ids, counts):
    for path in logs:
        relative = path.relative_to(MEDIATOR).as_posix()
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except ValueError:
                    counts["local_non_json_lines"] += 1
                    continue
                if not isinstance(row, dict) or not {"position", "moves", "result"} <= row.keys():
                    continue
                if row.get("match_id") in tracked_ids:
                    continue
                gray = row.get("gray_engine", row.get("gray"))
                blue = row.get("blue_engine", row.get("blue"))
                result = row["result"]
                if (not isinstance(gray, str) or not isinstance(blue, str)
                        or not isinstance(result, int) or abs(result) not in (1, 2, 3)
                        or not isinstance(row["position"], str) or not isinstance(row["moves"], list)
                        or not all(isinstance(move, str) for move in row["moves"])):
                    continue
                if row.get("match_id") is not None:
                    tracked_ids.add(row["match_id"])
                yield {"source": relative, "line": number, "match_id": row.get("match_id"),
                       "position": row["position"], "engines": [gray, blue], "moves": row["moves"],
                       "winner": 1 if result > 0 else -1, "result_type": "NTI"[abs(result) - 1]}


def prepare(output, old_glub, scratch):
    import itertools

    splits, fingerprints, historical_moves, tracked_ids = existing_games(old_glub, scratch)
    counts, snapshot = Counter(), {}
    accepted, rejected = [], []
    logs = sorted((MEDIATOR / "logs").rglob("*.jsonl"))
    records = itertools.chain(database_rows(tracked_ids, snapshot), local_rows(logs, tracked_ids, counts))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "games.jsonl").open("w", encoding="utf-8") as meta:
        for number, record in enumerate(records, 1):
            source = record["source"]
            counts["postgres_scanned" if source == "postgres" else "log_scanned"] += 1
            if number % 2000 == 0:
                print(f"Scanned {number:,} additional replays, accepted {len(accepted):,}", flush=True)
            board, moves, engines = record["position"], record["moves"], record["engines"]
            if not board or not moves:
                counts["empty_replays"] += 1
                continue
            fingerprint = replay_fingerprint(board, moves, engines)
            if fingerprint in fingerprints or (board, tuple(moves)) in historical_moves:
                counts["already_represented_replays"] += 1
                continue
            key = split_key(board)
            validation = splits.setdefault(key, split_for(key))
            try:
                rows = game_rows(board, moves, record["winner"], number, validation,
                                 normal_result=record["result_type"] == "N")
                if len(rows) == 0 or (validation and rows["key"][0].decode() != key):
                    raise ValueError("Empty replay or first position differs from recorded start")
            except (ValueError, IndexError, TypeError, AssertionError) as exc:
                rejected.append({"source": source, "match_id": record.get("match_id"), "line": record.get("line"),
                                 "reason": str(exc)})
                continue
            fingerprints.add(fingerprint)
            accepted.append(rows)
            meta.write(json.dumps({key: value for key, value in record.items() if key != "moves"} |
                                  {"game": number, "validation": validation, "rows": len(rows),
                                   "starting_d4": key, "replay_sha256": fingerprint}) + "\n")
            counts["validation_games" if validation else "training_games"] += 1
            counts["postgres_accepted" if source == "postgres" else "log_accepted"] += 1
    if not accepted:
        raise ValueError("No additional replay rows")
    rows = np.concatenate(accepted)
    del accepted
    train, val = rows[rows["validation"] == 0], rows[rows["validation"] == 1]
    np.save(output / "validation.npy", val)
    oriented = np.lib.format.open_memmap(output / "train.npy", mode="w+", dtype=rows.dtype,
                                         shape=(len(train) * 8,))
    for begin in range(0, len(train), 65536):
        batch = train[begin:begin + 65536]
        chunk = oriented[begin * 8:(begin + len(batch)) * 8]
        for transform in range(8):
            chunk[transform::8] = orient(batch, transform)
    oriented.flush()
    write_json(output / "rejected.json", rejected)
    manifest = {
        **snapshot, "counts": dict(counts), "rejected_games": len(rejected),
        "train_views": len(oriented), "train_rows": len(train), "validation_rows": len(val),
        "mediator_commit": subprocess.check_output(
            ["git", "-C", str(MEDIATOR), "rev-parse", "HEAD"], text=True).strip(),
        "files": {name: sha256(output / name) for name in ("train.npy", "validation.npy", "games.jsonl")},
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--old-glub", type=Path, default=REPO.parent / "santorini-davi-glub-61")
    parser.add_argument("--scratch", type=Path, default=REPO.parent / "santorini-davi-explore")
    args = parser.parse_args()
    if (args.output / "manifest.json").exists():
        parser.error("Use a new output directory for a fresh replay snapshot")
    prepare(args.output.resolve(), args.old_glub, args.scratch)


if __name__ == "__main__":
    main()
