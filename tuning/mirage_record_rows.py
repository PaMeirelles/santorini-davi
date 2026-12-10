"""Mirage: visit labels for any segment of Lord's corpus, each decision searched from its own row.

Segments are those of the frozen corpus split (split.npz): 0 old Glub self-play, 1 scratch rows,
2 fresh replays. In each segment one decision is 8 consecutive D4 views, view 0 in the game's own
frame; decision index = view index / 8. The old Glub segment is not stored as whole games (its game
ids group sampled positions, many of them mid-turn), so it cannot be replayed from turn starts the
way mirage_record.py replays the fresh matches. Instead each row's own state is the root: its
position and turn context go to the engine's positionstate command (corpus phases translated:
Prometheus's pre-move build is corpus phase 2, Hermes's second walk corpus phase 3, Hermes's power
build phase 1 without an active worker). On fresh and scratch rows this root gives the same legal
actions and the same visits as the turn start plus the turn's earlier actions.

Every decision gets a fresh tree (no reuse within the turn), searched to the budget in root visits.
Decisions: the segment's training rows of the split, shuffled with --seed, the first --decisions.
Resumable: stored decisions are skipped. The segment's decision index is cached in data/mirage/.

Usage: python mirage_record_rows.py run --name mirage-rec-glub --segment 0 --decisions N [--workers 4]
       python mirage_record_rows.py report --name mirage-rec-glub
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from davi_visits import Engine, PositionRefused
from mirage_record import ENGINE, EXE, build_id, counts, report_line
from visit_store import connect, ensure_run, insert_decision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))
from keyd_weights import FROZEN, OLD_GLUB, SCRATCH  # noqa: E402
from policy_ablation_data import load_rows, read_json  # noqa: E402

SEGMENTS = {0: "old Glub self-play", 1: "scratch rows", 2: "fresh replays"}
CACHE = HERE.parent / "data/mirage"
PROMETHEUS, PRE_MOVE, CORPUS_HERMES_SECOND, HERMES_SECOND = "9", 3, 3, 4


def segment_rows(segment):
    train, _, _ = load_rows(OLD_GLUB, SCRATCH, FROZEN / "replays")
    return train[segment]


def segment_index(segment):
    """(game id per decision, training-row mask per decision), cached."""
    path = CACHE / f"segment-{segment}-decisions.npz"
    if not path.exists():
        rows = segment_rows(segment)
        game = np.asarray(rows["game"][::8])
        if len(rows) % 8 or not (np.asarray(rows["game"][7::8]) == game).all():
            raise ValueError("segment is not 8 views per decision")
        with np.load(FROZEN / "split.npz") as split:
            keep = split[f"segment_{segment}"]
        train = np.zeros(len(game), dtype=bool)
        train[keep] = True
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, game=game, train=train)
    with np.load(path) as z:
        return z["game"], z["train"]


def selected_decisions(segment, decisions, seed):
    game, train = segment_index(segment)
    picked = np.flatnonzero(train)
    np.random.default_rng(seed).shuffle(picked)
    return picked[:decisions], game


def engine_state(row):
    """(position text, engine phase, active, origin, previous build, prebuilt) of a corpus row."""
    text = bytes(row["position"]).decode("ascii")
    god = text[51] if text[50] == "0" else text[52]
    phase = int(row["phase"])
    if god == PROMETHEUS and phase == 2:
        phase = PRE_MOVE
    elif phase == CORPUS_HERMES_SECOND:
        phase = HERMES_SECOND
    ctx = row["turn_context"]
    return (text, phase, int(ctx["active_worker"]), int(ctx["movement_origin"]), int(ctx["previous_build"]),
            int(ctx["prometheus_prebuilt"]))


def settings_for(args):
    return {"budget": args.budget, "seed": args.seed, "segment": args.segment, "segment_name": SEGMENTS[args.segment],
            "corpus": str(FROZEN), "split_sha256": read_json(FROZEN / "data-manifest.json")["split_sha256"],
            "selection": "segment training rows, shuffled with seed, first N",
            "tree": "positionstate root from the row, fresh tree per decision, searched to budget",
            "cpuct": 1.4, "fpu_value": 0, "solver": 1, "win_check": 1, "batch": 32}


def work(args):
    conn = connect()
    run_id = ensure_run(conn, args.name, "reanalysis", ENGINE, build_id(), settings_for(args))
    picked, game = selected_decisions(args.segment, args.decisions, args.seed)
    picked = np.sort(picked[args.shard::args.workers])  # in file order: fewer page faults
    rows = segment_rows(args.segment)
    with conn.cursor() as cur:
        cur.execute("SELECT corpus_decision FROM tb_visit_decisions WHERE run_id = %s", (run_id,))
        done = {r[0] for r in cur.fetchall()}
    eng = Engine(EXE)
    stats = {"decisions": 0, "refused": 0}
    cur = conn.cursor()
    for n, decision in enumerate(int(d) for d in picked):
        if decision in done:
            continue
        row = rows[8 * decision]
        state = engine_state(row)
        try:
            eng.position_state(*state)
        except PositionRefused:
            stats["refused"] += 1
            continue
        t0 = time.perf_counter()
        out = eng.go(maxvisits=args.budget)
        insert_decision(cur, run_id, None, None, state[0], (), args.budget, int(row["policy"]), out,
                        round(time.perf_counter() - t0, 3), corpus_decision=decision, corpus_segment=args.segment,
                        corpus_game=int(game[decision]))
        stats["decisions"] += 1
        if stats["decisions"] % 200 == 0:
            conn.commit()
        if stats["decisions"] % 5000 == 0:
            print(f"worker {args.shard}: {json.dumps(stats)}", flush=True)
    conn.commit()
    eng.close()
    print(f"worker {args.shard} finished: {json.dumps(stats)}", flush=True)


def run(args):
    picked, _ = selected_decisions(args.segment, args.decisions, args.seed)
    conn = connect()
    ensure_run(conn, args.name, "reanalysis", ENGINE, build_id(), settings_for(args),
               f"Mirage: Lord 10.0.0 visit distributions for the {SEGMENTS[args.segment]} of its training corpus.")
    base = [sys.executable, str(Path(__file__).resolve()), "work", "--name", args.name, "--segment",
            str(args.segment), "--budget", str(args.budget), "--decisions", str(args.decisions), "--seed",
            str(args.seed), "--workers", str(args.workers)]
    procs = [subprocess.Popen(base + ["--shard", str(i)], cwd=HERE) for i in range(args.workers)]
    print(f"{len(picked)} training decisions of the {SEGMENTS[args.segment]}, {args.workers} workers at "
          f"{args.budget} visits", flush=True)
    start, first = time.time(), counts(conn, args.name)[0]
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        n = counts(conn, args.name)[0]
        rate = (n - first) / max(1.0, time.time() - start) * 3600
        print(f"PROGRESS {n}/{len(picked)} {rate:.0f} decisions/h", flush=True)
    print("RESULT " + report_line(conn, args.name, len(picked)), flush=True)
    return 1 if any(p.returncode for p in procs) else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "work"):
        p = sub.add_parser(cmd)
        p.add_argument("--name", required=True)
        p.add_argument("--segment", type=int, choices=sorted(SEGMENTS), required=True)
        p.add_argument("--budget", type=int, default=3200)
        p.add_argument("--decisions", type=int, required=True)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--shard", type=int, default=0)
    rep = sub.add_parser("report")
    rep.add_argument("--name", required=True)
    args = ap.parse_args()
    if args.cmd == "run":
        return run(args)
    if args.cmd == "work":
        return work(args)
    print(report_line(connect(), args.name))


if __name__ == "__main__":
    sys.exit(main())
