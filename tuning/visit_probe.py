"""Budget probe for visit-distribution policy targets (Davi visits build), stored in PostgreSQL.

Sample: decisions from Bis 8.0.0 60 s self-play matches in tb_matches: a random turn of a
random match, then a random decision step of the turn the game played (so move, build, extra
build, Prometheus pre-move and Hermes second-walk roots all appear). Decisions the turn win
check answers, or with one legal action, are stored once and not searched further.

Per decision, one tree is grown to each budget in turn (go maxvisits B with tree reuse, so the
search continues rather than restarting), and the root's visit distribution is stored at every
budget in tb_visit_decisions; the last budget is the reference. The report compares each
budget's distribution (and the raw network prior) with the reference: top-choice agreement
and total variation distance, overall and per phase. Resumable: stored decisions are skipped.

Usage: python visit_probe.py run [--name visit-probe-1] [--positions 500]
           [--exe engines/lord_D/Davi_10.0.0_Lord_D.exe --engine Davi_10.0.0_Lord]
       python visit_probe.py report [--name visit-probe-1]
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from davi_visits import VISITS_EXE, Engine, PositionRefused
from visit_store import connect, ensure_run, ensure_turns, insert_decision, load_matches

HERE = Path(__file__).resolve().parent
BUDGETS = [100, 200, 400, 800, 1600, 3200, 6400, 12800]
SAMPLE_ENGINE = "Davi_8.0.0_Bis"   # positions come from its 60 s self-play
SELFPLAY_60S = f"""m.node_budget IS NULL AND (
    SELECT count(*) FROM tb_match_participants p JOIN tb_engines e USING (engine_id)
    WHERE p.match_id = m.match_id AND e.engine_name = '{SAMPLE_ENGINE}' AND p.starting_time_ms = 60000) = 2"""


def sample_decisions(eng, matches, count, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        match = rng.choice(matches)
        ply = rng.randrange(len(match.moves))
        pos = match.position
        for move in match.moves[:ply]:
            eng.position(pos)
            _, pos = eng.turnactions(move)
            if pos in (None, "won"):
                break
        if pos in (None, "won"):
            continue
        eng.position(pos)
        actions, _ = eng.turnactions(match.moves[ply])
        if not actions:
            continue
        step = rng.randrange(len(actions))
        try:  # a recorded trailing pass can follow a turn the engine already ended
            eng.position(pos, actions[:step])
        except PositionRefused:
            continue
        out.append((match, ply + 1, pos, actions[:step], actions[step]))
    return out


def build_id(exe):
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                            text=True).stdout.strip()
    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=HERE, capture_output=True,
                            text=True).stdout.strip()
    return f"{Path(exe).name} {branch}@{commit}"


def run(args):
    budgets = [b for b in BUDGETS if b < args.ref] + [args.ref]
    settings = {"budgets": budgets, "positions": args.positions, "seed": args.seed,
                "sample": f"{SAMPLE_ENGINE} self-play, 60 s clock", "cpuct": 1.4, "fpu_value": 0,
                "solver": 1, "win_check": 1, "reuse": 1, "batch": 32}
    conn = connect()
    run_id = ensure_run(conn, args.name, "probe", args.engine, build_id(args.exe), settings,
                        "Budget probe: one tree per decision grown through every budget; the last is the reference.")
    matches = load_matches(conn, SELFPLAY_60S)
    eng = Engine(args.exe)
    decisions = sample_decisions(eng, matches, args.positions, args.seed)
    with conn.cursor() as cur:
        cur.execute("""SELECT DISTINCT match_id, ply, prefix FROM tb_visit_decisions WHERE run_id = %s
                       AND (budget = %s OR win_check OR cardinality(actions) = 1)""", (run_id, args.ref))
        done = {(m, p, tuple(x)) for m, p, x in cur.fetchall()}
    print(f"{len(matches)} matches, {len(decisions)} decisions, {len(done)} already stored", flush=True)
    for index, (match, ply, pos, prefix, played) in enumerate(decisions):
        if (match.match_id, ply, tuple(prefix)) in done:
            continue
        eng.newgame()
        eng.position(pos, prefix)
        with conn.cursor() as cur:
            ensure_turns(cur, match)
            for b in budgets:
                t0 = time.perf_counter()
                out = eng.go(maxvisits=b)
                insert_decision(cur, run_id, match.match_id, ply, pos, prefix, b, played, out,
                                round(time.perf_counter() - t0, 3))
                root = out.decisions[0]
                if root.source == "wincheck" or len(root.children) < 2:
                    break
        conn.commit()
        done.add((match.match_id, ply, tuple(prefix)))
        print(f"PROGRESS {index + 1}/{len(decisions)} match {match.match_id} ply {ply} phase {root.phase}", flush=True)
    eng.close()
    print("RESULT " + " | ".join(report_lines(conn, args.name)), flush=True)


def tvd(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def report_lines(conn, name):
    with conn.cursor() as cur:
        cur.execute("SELECT run_id, settings FROM tb_visit_runs WHERE name = %s", (name,))
        run_id, settings = cur.fetchone()
        budgets = settings["budgets"]
        ref = budgets[-1]
        cur.execute("""SELECT match_id, ply, prefix, budget, phase, proven, best, win_check, actions,
                              child_visits, child_prior, evaluations, seconds
                       FROM tb_visit_decisions WHERE run_id = %s""", (run_id,))
        rows = cur.fetchall()
    by_decision = defaultdict(dict)
    for r in rows:
        by_decision[(r[0], r[1], tuple(r[2]))][r[3]] = r
    complete = [d for d in by_decision.values() if ref in d]
    trivial = sum(1 for d in by_decision.values() if ref not in d)
    proven = [d for d in complete if d[ref][5]]
    open_rows = [d for d in complete if not d[ref][5]]
    seconds = sum(r[12] or 0 for r in rows)
    evals = sum(r[11] for r in rows)
    if not complete:
        return [f"{len(by_decision)} decisions stored, none searched to the reference yet"]
    lines = [f"{len(complete)} decisions searched to {ref} visits ({len(proven)} proven by the reference, left out; "
             f"{trivial} forced or win-check skipped), about {evals / max(seconds, 1e-9):.0f} evaluations a second"]
    groups = defaultdict(list)
    for d in open_rows:
        phase = d[ref][4]
        groups["all"].append(d)
        groups["move" if phase in (0, 4) else "pre-move" if phase == 3 else "build"].append(d)

    def dist(row):
        total = sum(row[9])
        return {a: n / total for a, n in zip(row[8], row[9]) if n} if total else {}

    for name in ("all", "move", "build", "pre-move"):
        sample = groups.get(name)
        if not sample:
            continue
        parts = []
        for b in ["prior"] + budgets[:-1]:
            agree = distance = 0.0
            for d in sample:
                ref_row = d[ref]
                target = dist(ref_row)
                if b == "prior":
                    p = dict(zip(ref_row[8], ref_row[10]))
                    choice = max(p, key=p.get)
                else:
                    p = dist(d[b])
                    choice = d[b][6]
                agree += choice == ref_row[6]
                distance += tvd(p, target)
            parts.append(f"{b} {100 * agree / len(sample):.0f}%/{distance / len(sample):.2f}")
        lines.append(f"{name} ({len(sample)}): " + ", ".join(parts))
    return lines


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", default="visit-probe-1")
    r.add_argument("--positions", type=int, default=500)
    r.add_argument("--ref", type=int, default=51200)
    r.add_argument("--seed", type=int, default=12)
    r.add_argument("--exe", default=str(VISITS_EXE), help="visits build (weights from its folder)")
    r.add_argument("--engine", default="Davi_8.0.0_Bis", help="tb_engines name of the network it plays as")
    rep = sub.add_parser("report")
    rep.add_argument("--name", default="visit-probe-1")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        print("Each budget: top choice agreeing with the reference / total variation distance to it.")
        for line in report_lines(connect(), args.name):
            print(line)


if __name__ == "__main__":
    sys.exit(main())
