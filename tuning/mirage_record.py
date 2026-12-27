"""Mirage: relabel Lord's training corpus with MCTS visit distributions, stored in PostgreSQL.

Corpus: the fresh PostgreSQL replays of the frozen Bis/Knight/Lord corpus
(santorini-davi-policy-elo/data/policy-head-elo-mapped/replays). In train.npy one decision is 8
consecutive D4 views, view 0 in the game's own frame, games contiguous and in order; decision
index = view index / 8, stored as tb_visit_decisions.corpus_decision.

Per game (training games of PostgreSQL origin, shuffled with --seed, the first --games taken):
replay the match's moves_text; each turn's corpus actions must be the same set the engine's
turnactions gives for the move (the corpus order is kept: Hermes's two walks, for one, can be
listed in either order). Each turn starts a fresh tree (newgame); later steps of the turn reuse it
and are topped up to the budget (go maxvisits counts inherited visits). Decisions the engine
refuses (a recorded trailing pass after a turn it already ended) are left out; games that do not
line up are skipped and counted.

Workers are subprocesses of this script (one engine each); the parent prints PROGRESS from the
database every minute. Resumable: stored decisions are skipped.

Usage: python mirage_record.py run --name mirage-rec-1 [--budget 3200] [--games 4000] [--workers 3]
       python mirage_record.py report --name mirage-rec-1
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from davi_visits import Engine, PositionRefused
from visit_store import connect, ensure_run, ensure_turns, insert_decision, load_matches

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parents[1] / "santorini-davi-policy-elo/data/policy-head-elo-mapped/replays"
EXE = HERE / "engines/lord_D/Davi_10.0.0_Lord_D.exe"
ENGINE = "Davi_10.0.0_Lord"
# Registered engine whose network labels -> visits build next to that network.
TEACHERS = {ENGINE: EXE, "Davi_13.0.2_Magnus": HERE / "engines/magnus_D/Davi_13.0.2_Magnus_D.exe"}


def own_worker(pos, square):
    """Whether the side to move has a worker on the square at the start of the turn."""
    cell = ord(square[0]) - ord("a") + 5 * (int(square[1]) - 1)
    return pos[2 * cell + 1] == ("G" if pos[50] == "0" else "B")


def turn_actions(eng, move, pos):
    """turnactions, with the game logs' spelled-out Hermes double walk (c2c3c3c4c5: walk, walk,
    build) collapsed to the engine's form (c2c4c5: start, final square, build) when needed. With
    an own worker on the middle square the text is two workers, the first entering the square the
    second leaves, and is not collapsed."""
    actions, nxt = eng.turnactions(move)
    if actions is None and len(move) == 10 and move[2:4] == move[4:6] and not own_worker(pos, move[4:6]):
        actions, nxt = eng.turnactions(move[:2] + move[6:])
    return actions, nxt


def line_up(eng, match, first, count, played):
    """The match's turns as (ply, turn start, corpus actions, first decision index), or (None, why).

    A turn's corpus actions must be the set turnactions reads from the move text (the corpus order
    is kept). Move texts the engine cannot read (Atlas domes written with D, Hermes moving both
    workers) are lined up from the corpus actions with turnfromactions instead, and so are turns
    where the corpus swaps which Hermes worker went where but reaches the same position. The one or
    two actions the corpus may record after the winning move are left out."""
    turns, pos, cursor, nxt = [], match.position, first, None
    for ply, move in enumerate(match.moves, start=1):
        eng.position(pos)
        actions, nxt = turn_actions(eng, move, pos)
        if actions is None:
            used, nxt = eng.turnfromactions([int(a) for a in played[cursor:first + count]])
            if used is None:
                return None, "unreadable move"
            actions = [int(a) for a in played[cursor:cursor + used]]
        rows = [int(a) for a in played[cursor:cursor + len(actions)]]
        if sorted(rows) != sorted(actions):
            used, same = eng.turnfromactions([int(a) for a in played[cursor:first + count]])
            if used is None or same != nxt:
                return None, "action set differs"
            rows = [int(a) for a in played[cursor:cursor + used]]
        turns.append((ply, pos, rows, cursor))
        cursor += len(rows)
        if nxt == "won":
            break
        pos = nxt
    left = first + count - cursor
    if left and not (nxt == "won" and 0 < left <= 2):
        return None, "decision count differs"
    return turns, None


def corpus_index(corpus):
    """game -> (first decision index, decision count) and the view-0 played actions."""
    views = np.load(corpus / "train.npy", mmap_mode="r")
    game = np.asarray(views["game"][::8])
    if len(views) % 8 or not (np.asarray(views["game"][7::8]) == game).all():
        raise ValueError("train.npy is not 8 views per decision")
    ids, start, count = np.unique(game, return_index=True, return_counts=True)
    if not (np.diff(start) == count[:-1]).all():
        raise ValueError("train.npy games are not contiguous")
    return {int(g): (int(s), int(c)) for g, s, c in zip(ids, start, count)}, np.asarray(views["policy"][::8])


def selected_games(corpus, games, seed):
    with (corpus / "games.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    train = [g for g in rows if not g["validation"] and g["source"] == "postgres"]
    random.Random(seed).shuffle(train)
    return train[:games]


def copies(args):
    """Repeated turn states are copied, not searched again (segments after the frozen corpus)."""
    return args.segment > 2


def shard_games(games, args):
    """This worker's games. With copying, games from one start go to one worker (they share openings)."""
    if copies(args):
        return [g for g in games if zlib.crc32(g["position"].encode()) % args.workers == args.shard]
    return games[args.shard::args.workers]


def copy_decision(cur, run_id, args, source, target, match_id, ply, played):
    """Stores the search of corpus decision source again as decision target."""
    cur.execute("""
        INSERT INTO tb_visit_decisions (run_id, match_id, ply, position, prefix, budget, phase, played,
            visits, inherited, evaluations, q, proven, proof_dist, best, win_check,
            actions, child_visits, child_q, child_prior, child_proven, child_proof_dist, seconds,
            corpus_decision, corpus_segment)
        SELECT run_id, %s, %s, position, prefix, budget, phase, CASE WHEN %s = ANY (actions) THEN %s END,
            visits, inherited, evaluations, q, proven, proof_dist, best, win_check,
            actions, child_visits, child_q, child_prior, child_proven, child_proof_dist, seconds,
            %s, corpus_segment
        FROM tb_visit_decisions
        WHERE run_id = %s AND corpus_segment = %s AND corpus_decision = %s AND budget = %s
        ON CONFLICT DO NOTHING""",
        (match_id, ply, played, played, target, run_id, args.segment, source, args.budget))
    return cur.rowcount == 1


def settings_for(args):
    manifest = json.loads((args.corpus / "manifest.json").read_text(encoding="utf-8"))
    # Only for new segments, so the settings of the segment 2 runs stay as stored.
    repeats = {"repeats": "a turn state already searched by the same worker is copied"} if copies(args) else {}
    return {**repeats, "budget": args.budget, "seed": args.seed,
            "corpus": str(args.corpus), "corpus_train_sha256": manifest["files"]["train.npy"],
            "selection": "training games of postgres origin, shuffled with seed, first N",
            "tree": "newgame per turn, reuse within the turn, every decision topped up to budget",
            "cpuct": 1.4, "fpu_value": 0, "solver": 1, "win_check": 1, "batch": 32}


def build_id(exe=EXE):
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                            text=True).stdout.strip()
    return f"{exe.name} mirage@{commit}"


def work(args):
    conn = connect()
    run_id = ensure_run(conn, args.name, "reanalysis", args.teacher, build_id(TEACHERS[args.teacher]), settings_for(args))
    index, played = corpus_index(args.corpus)
    games = selected_games(args.corpus, args.games, args.seed)
    games = shard_games(games, args)
    with conn.cursor() as cur:
        cur.execute("SELECT corpus_decision FROM tb_visit_decisions WHERE run_id = %s AND corpus_decision IS NOT NULL",
                    (run_id,))
        done = {r[0] for r in cur.fetchall()}
    eng = Engine(TEACHERS[args.teacher])
    stats = {"games": 0, "skipped_games": 0, "decisions": 0, "refused": 0, "copied": 0}
    searched = {}  # turn state -> corpus decision that searched it
    for game in games:
        first, count = index[game["game"]]
        if all(d in done for d in range(first, first + count)):
            continue
        matches = load_matches(conn, "m.match_id = %s", (game["match_id"],))
        if not matches or matches[0].position != game["position"]:
            stats["skipped_games"] += 1
            continue
        match = matches[0]
        turns, reason = line_up(eng, match, first, count, played)
        if turns is None:
            stats["skipped_games"] += 1
            continue
        with conn.cursor() as cur:
            ensure_turns(cur, match)
            for ply, pos, rows, base in turns:
                eng.newgame()
                for step, action in enumerate(rows):
                    decision = base + step
                    state = hash((pos, *rows[:step]))
                    if decision in done:
                        searched.setdefault(state, decision)
                        continue
                    if copies(args) and state in searched and copy_decision(
                            cur, run_id, args, searched[state], decision, match.match_id, ply, action):
                        stats["copied"] += 1
                        continue
                    try:
                        eng.position(pos, rows[:step])
                    except PositionRefused:
                        stats["refused"] += 1
                        break  # the rest of this turn is past the engine's end of turn
                    t0 = time.perf_counter()
                    out = eng.go(maxvisits=args.budget)
                    insert_decision(cur, run_id, match.match_id, ply, pos, rows[:step], args.budget, action,
                                    out, round(time.perf_counter() - t0, 3), corpus_decision=decision,
                                    corpus_segment=args.segment)
                    searched[state] = decision
                    stats["decisions"] += 1
        conn.commit()
        stats["games"] += 1
        if stats["games"] % 25 == 0:
            print(f"worker {args.shard}: {json.dumps(stats)}", flush=True)
    eng.close()
    print(f"worker {args.shard} finished: {json.dumps(stats)}", flush=True)


def counts(conn, name):
    with conn.cursor() as cur:
        cur.execute("""SELECT count(*), count(*) FILTER (WHERE win_check), count(*) FILTER (WHERE cardinality(actions) = 1),
                              coalesce(sum(evaluations), 0), coalesce(sum(seconds), 0)
                       FROM tb_visit_decisions d JOIN tb_visit_runs r USING (run_id) WHERE r.name = %s""", (name,))
        return cur.fetchone()


def run(args):
    games = selected_games(args.corpus, args.games, args.seed)
    index, _ = corpus_index(args.corpus)
    total = sum(index[g["game"]][1] for g in games)
    conn = connect()
    ensure_run(conn, args.name, "reanalysis", args.teacher, build_id(TEACHERS[args.teacher]), settings_for(args),
               f"{args.teacher} visit distributions for the replays in {args.corpus}.")
    base = [sys.executable, str(Path(__file__).resolve()), "work", "--name", args.name, "--budget", str(args.budget),
            "--games", str(args.games), "--seed", str(args.seed), "--workers", str(args.workers),
            "--corpus", str(args.corpus), "--segment", str(args.segment), "--teacher", args.teacher]
    procs = [subprocess.Popen(base + ["--shard", str(i)], cwd=HERE) for i in range(args.workers)]
    print(f"{len(games)} games, {total} corpus decisions, {args.workers} workers at {args.budget} visits", flush=True)
    start, first = time.time(), counts(conn, args.name)[0]
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        n = counts(conn, args.name)[0]
        rate = (n - first) / max(1.0, time.time() - start) * 3600
        print(f"PROGRESS {n}/{total} {rate:.0f} decisions/h", flush=True)
    codes = [p.returncode for p in procs]
    print("RESULT " + report_line(conn, args.name, total), flush=True)
    return 1 if any(codes) else 0


def report_line(conn, name, total=None):
    n, wincheck, forced, evaluations, seconds = counts(conn, name)
    speed = evaluations / seconds if seconds else 0
    of = f"/{total}" if total else ""
    return (f"{name}: {n}{of} decisions stored ({wincheck} win-check, {forced} single-action), "
            f"{speed:.0f} evaluations/s per worker")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "work"):
        p = sub.add_parser(cmd)
        p.add_argument("--name", required=True)
        p.add_argument("--budget", type=int, default=3200)
        p.add_argument("--games", type=int, default=4000)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--shard", type=int, default=0)
        p.add_argument("--corpus", type=Path, default=CORPUS, help="output of training/prepare_current_replays.py")
        p.add_argument("--segment", type=int, default=2, help="corpus_segment stored with the decisions")
        p.add_argument("--teacher", choices=sorted(TEACHERS), default=ENGINE)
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
