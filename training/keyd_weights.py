"""Keyd: per-row Elo offsets and policy-loss weighting functions for the Neptune-head experiment.

Each training row of the frozen Bis policy corpus (policy-head-elo-mapped: same rows, order and
D4 draws as Davi 8.1.0-8.1.3) gets the offset of its mover's aspect Elo from the median rated
aspect of the same god, read from a contextual-model ladder. Offsets are stored once per ladder
(deviations.npz); a weighting function turns them into policy-loss weights at training time, so
several functions train on identical rows. Unrated movers, after the closest-relative fallback of
policy_rating_proxies, get offset 0 (the median).

Weightings (normalized to mean 1 over the training rows):
    none                    every row 1
    linear:SPAN:LO:HI       clip(1 + d / SPAN, LO, HI); linear:1000:0.5:1.5 is Davi 8.1.2/8.1.3
    sigmoid:SCALE           1 / (1 + exp(-d / SCALE)), centred on the god's median aspect

Usage:
    python keyd_weights.py prepare OUT --ladder LADDER.json [--data DIR]
    python keyd_weights.py report OUT [--spec SPEC ...]
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from paths import MEDIATOR, REPO
from policy_ablation_data import (GOD_CODES, canonical_engine, checked, exclude_validation, fresh_pairs,
                                  load_rows, new_pairs, old_pairs, read_json, sha256, write_json)
from policy_rating_proxies import rating_proxy

FROZEN = REPO.parent / "santorini-davi-policy-elo" / "data" / "policy-head-elo-mapped"
OLD_GLUB = REPO.parent / "santorini-davi-glub-61"
SCRATCH = REPO.parent / "santorini-davi-explore"
REPORT_SPECS = ("linear:1000:0.5:1.5", "sigmoid:800", "sigmoid:400", "sigmoid:200", "sigmoid:100", "sigmoid:50")


def ladder_offsets(path):
    """(engine, god code) -> aspect Elo minus the median rated aspect Elo of that god."""
    scores, by_god = {}, defaultdict(list)
    for row in read_json(path)["aspects"]:
        if row["status"] != "rated" or row["elo"] is None:
            continue
        key = canonical_engine(row["engine"]), GOD_CODES[row["god_id"]]
        elo = float(row["elo"])
        if not np.isfinite(elo) or (key in scores and scores[key] != elo):
            raise ValueError(f"Inconsistent Elo for {key}")
        scores[key] = elo
        by_god[key[1]].append(elo)
    if set(by_god) != set(GOD_CODES):
        raise ValueError("Expected a ladder with rated aspects for all twelve gods")
    centers = {god: float(np.median(values)) for god, values in by_god.items()}
    return {key: elo - centers[key[1]] for key, elo in scores.items()}, centers


def offset_table(pairs, offsets):
    """Per (game, side) offset; NaN where neither the aspect nor a proxy is rated."""
    by_game = {game: (engines, gods) for game, engines, gods in pairs}
    table = np.full((max(by_game) + 1, 2), np.inf, dtype=np.float32)  # inf: no such game
    resolved, sources = {}, {}
    for game, (engines, gods) in by_game.items():
        for side, (name, god) in enumerate(zip(engines, gods, strict=True)):
            key = canonical_engine(name), god
            if key in offsets:
                table[game, side], sources[game * 2 + side] = offsets[key], ("direct", key)
                continue
            if key not in resolved:
                resolved[key] = rating_proxy(*key, offsets)
            proxy = resolved[key]
            if proxy is None:
                table[game, side], sources[game * 2 + side] = np.nan, ("missing", key)
            else:
                table[game, side], sources[game * 2 + side] = offsets[proxy[0], god], ("proxy", key)
    return table, sources


def prepare(out, ladder, data=FROZEN, old_glub=OLD_GLUB, scratch=SCRATCH):
    frozen = read_json(data / "data-manifest.json")
    train, val, _ = load_rows(old_glub, scratch, data / "replays")
    with np.load(checked(data / "split.npz", frozen["split_sha256"])) as split:
        keeps = [split[f"segment_{i}"] for i in range(len(train))]
    keys = np.unique(np.concatenate([rows["key"] for rows in val]))
    offsets, centers = ladder_offsets(ladder)
    corpus = old_glub / "data/glub-61-corpus"
    replay = read_json(data / "replays" / "manifest.json")
    pairs = (old_pairs(corpus), new_pairs(scratch, MEDIATOR), fresh_pairs(data / "replays", replay["files"]["games.jsonl"]))
    parts, rows_by_source = [], Counter()
    missing = Counter()
    for rows, keep, game_pairs in zip(train, keeps, pairs, strict=True):
        if not np.array_equal(keep, exclude_validation(rows[::8], keys)):
            raise ValueError("The frozen split no longer matches the corpus")
        table, sources = offset_table(game_pairs, offsets)
        values = np.empty(len(keep), dtype=np.float32)
        counts = np.zeros(table.size, dtype=np.int64)
        for begin in range(0, len(keep), 100_000):
            block = rows[8 * keep[begin:begin + 100_000]]
            participants = block["game"] * 2 + (block["position"][:, 50] == ord("1"))
            values[begin:begin + len(block)] = table.ravel()[participants]
            counts += np.bincount(participants, minlength=table.size)
        if np.isinf(values).any():
            raise ValueError("Training rows could not be matched to their replay participants")
        for index, (kind, key) in sources.items():
            rows_by_source[kind] += int(counts[index])
            if kind == "missing":
                missing[key] += int(counts[index])
        parts.append(values)
    deviation = np.concatenate(parts)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "deviations.npz", deviation=deviation)
    rated = deviation[np.isfinite(deviation)]
    manifest = {
        "ladder": str(ladder), "ladder_sha256": sha256(ladder),
        "frozen_data": str(data), "frozen_split_sha256": frozen["split_sha256"],
        "rows": len(deviation), "rows_by_rating_source": dict(rows_by_source),
        "unrated_rows_by_aspect": [{"engine": e, "god_code": g, "rows": n} for (e, g), n in missing.most_common()],
        "god_median_elo": centers,
        "row_offset_quantiles": {str(q): float(np.quantile(rated, q)) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)},
        "deviations_sha256": sha256(out / "deviations.npz"),
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def validation_deviations(val, ladder, data=FROZEN, old_glub=OLD_GLUB, scratch=SCRATCH):
    """Offsets of the held-out rows' movers (val as load_rows returns it), by the training-row rule."""
    frozen = read_json(data / "data-manifest.json")
    pairs = (old_pairs(old_glub / "data/glub-61-corpus"), new_pairs(scratch, MEDIATOR),
             fresh_pairs(data / "replays", frozen["fresh_replay_manifest"]["files"]["games.jsonl"]))
    offsets, _ = ladder_offsets(ladder)
    parts = []
    for rows, game_pairs in zip(val, pairs, strict=True):
        table, _ = offset_table(game_pairs, offsets)
        parts.append(table.ravel()[rows["game"] * 2 + (rows["position"][:, 50] == ord("1"))])
    deviation = np.concatenate(parts)
    if np.isinf(deviation).any():
        raise ValueError("Validation rows could not be matched to their replay participants")
    return deviation


def weights(deviation, spec):
    d = np.nan_to_num(deviation.astype(np.float64), nan=0.0)
    kind, *params = spec.split(":")
    if kind == "none":
        w = np.ones_like(d)
    elif kind == "linear":
        span, low, high = map(float, params)
        w = np.clip(1 + d / span, low, high)
    elif kind == "sigmoid":
        (scale,) = map(float, params)
        w = 1 / (1 + np.exp(-d / scale))
    else:
        raise ValueError(f"Unknown weighting {spec}")
    w /= w.mean()
    return w.astype(np.float32)


def effective_fraction(w):
    w = w.astype(np.float64)
    return float(w.sum() ** 2 / (len(w) * np.dot(w, w)))


def load_deviations(out):
    manifest = read_json(out / "manifest.json")
    with np.load(checked(out / "deviations.npz", manifest["deviations_sha256"])) as stored:
        return stored["deviation"], manifest


def report(out, specs):
    deviation, manifest = load_deviations(out)
    q = manifest["row_offset_quantiles"]
    print(f"{manifest['rows']} rows; ladder {manifest['ladder']}")
    print("row offset from the god median, 5/25/50/75/95%: " +
          " / ".join(f"{q[k]:+.0f}" for k in ("0.05", "0.25", "0.5", "0.75", "0.95")))
    strong = np.nan_to_num(deviation, nan=0.0) > 0
    for spec in specs:
        w = weights(deviation, spec)
        print(f"{spec}: effective sample {100 * effective_fraction(w):.0f}%, "
              f"share of loss on rows above the median {100 * w[strong].sum() / w.sum():.0f}% "
              f"(unweighted {100 * strong.mean():.0f}%), weight range {w.min():.2f}-{w.max():.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("out", type=Path)
    p.add_argument("--ladder", type=Path, required=True)
    p.add_argument("--data", type=Path, default=FROZEN)
    r = sub.add_parser("report")
    r.add_argument("out", type=Path)
    r.add_argument("--spec", action="append")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out.resolve(), args.ladder.resolve(), args.data.resolve())
        report(args.out.resolve(), REPORT_SPECS)
    else:
        report(args.out.resolve(), args.spec or REPORT_SPECS)


if __name__ == "__main__":
    main()
