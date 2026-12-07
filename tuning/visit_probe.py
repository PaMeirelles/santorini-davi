"""Budget probe for visit-distribution policy targets (Davi visits build).

Sample: decisions from Bis 8.0.0 60 s self-play games: a random turn of a random game, then a
random decision step of the actually played turn (so move, build, extra-build, Prometheus
pre-move and Hermes second-walk roots all appear). Decisions with one legal action or a win the
turn win check finds are skipped.

Per decision, one tree is grown to each budget in turn (go maxvisits B with tree reuse, so the
search continues rather than restarting), and the root's visit distribution is recorded at
every budget, the last being the reference. The report compares each budget's distribution
(and the raw network prior) with the reference: top-choice agreement and total variation
distance, overall and per phase.

Usage: python visit_probe.py run --out runs/visit-probe.jsonl [--positions 500]
       python visit_probe.py report runs/visit-probe.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from davi_visits import Engine, load_games

BUDGETS = [100, 200, 400, 800, 1600, 3200, 6400, 12800]
PHASES = {0: "move", 1: "build", 2: "extra build", 3: "pre-move", 4: "second walk"}


def sample_decisions(eng, count, seed):
    games = load_games()
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        game = rng.choice(games)
        ply = rng.randrange(len(game["moves"]))
        pos = game["position"]
        ok = True
        for move in game["moves"][:ply]:
            eng.position(pos)
            _, pos = eng.turnactions(move)
            if pos in (None, "won"):
                ok = False
                break
        if not ok:
            continue
        eng.position(pos)
        actions, _ = eng.turnactions(game["moves"][ply])
        if not actions:
            continue
        step = rng.randrange(len(actions))
        out.append({"match_id": game["match_id"], "ply": ply, "position": pos,
                    "prefix": actions[:step], "played": actions[step]})
    return out


def run(args):
    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            row = json.loads(line)
            done.add(row["index"])
    budgets = BUDGETS + [args.ref]
    eng = Engine()
    decisions = sample_decisions(eng, args.positions, args.seed)
    with out_path.open("a", encoding="utf-8") as f:
        for index, d in enumerate(decisions):
            if index in done:
                continue
            eng.newgame()
            eng.position(d["position"], d["prefix"])
            row = dict(d, index=index, budgets={})
            t0 = time.perf_counter()
            for b in budgets:
                res = eng.go(maxvisits=b)
                root = res.decisions[0]
                if root.source == "wincheck" or len(root.children) < 2:
                    row["skipped"] = "wincheck" if root.source == "wincheck" else "forced"
                    break
                row["phase"] = root.phase
                row["prior"] = {c.action: c.prior for c in root.children}
                row["budgets"][b] = {"n": root.visits, "q": root.q, "proven": root.proven,
                                     "best": root.best,
                                     "visits": {c.action: c.visits for c in root.children if c.visits}}
            row["seconds"] = round(time.perf_counter() - t0, 2)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"PROGRESS {index + 1}/{len(decisions)} decision {index} "
                  f"phase {PHASES.get(row.get('phase'), row.get('skipped'))} {row['seconds']} s", flush=True)
    eng.close()
    print("RESULT " + " | ".join(report_lines(out_path)), flush=True)


def tvd(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def normalize(visits):
    total = sum(visits.values())
    return {int(a): n / total for a, n in visits.items()} if total else {}


def report_lines(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    rows = [r for r in rows if "skipped" not in r]
    if not rows:
        return ["no decisions yet"]
    ref = max(int(b) for b in rows[0]["budgets"])
    proven = [r for r in rows if r["budgets"][str(ref)]["proven"]]
    open_rows = [r for r in rows if not r["budgets"][str(ref)]["proven"]]
    seconds = sum(r["seconds"] for r in rows)
    evals = sum(r["budgets"][str(ref)]["n"] for r in rows)
    lines = [f"{len(rows)} decisions ({len(proven)} proven by the reference, left out), "
             f"reference {ref} visits, about {evals / max(seconds, 1e-9):.0f} visits a second"]
    groups = defaultdict(list)
    for r in open_rows:
        groups["all"].append(r)
        groups["move" if r["phase"] in (0, 4) else "pre-move" if r["phase"] == 3 else "build"].append(r)
    for name in ("all", "move", "build", "pre-move"):
        sample = groups.get(name)
        if not sample:
            continue
        parts = []
        for b in ["prior"] + BUDGETS:
            agree = dist = 0.0
            for r in sample:
                target = normalize(r["budgets"][str(ref)]["visits"])
                best = r["budgets"][str(ref)]["best"]
                if b == "prior":
                    p = {int(a): v for a, v in r["prior"].items()}
                    choice = max(p, key=p.get)
                else:
                    p = normalize(r["budgets"][str(b)]["visits"])
                    choice = r["budgets"][str(b)]["best"]
                agree += choice == best
                dist += tvd(p, target)
            parts.append(f"{b} {100 * agree / len(sample):.0f}%/{dist / len(sample):.2f}")
        lines.append(f"{name} ({len(sample)}): " + ", ".join(parts))
    return lines


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--positions", type=int, default=500)
    r.add_argument("--ref", type=int, default=51200)
    r.add_argument("--seed", type=int, default=12)
    rep = sub.add_parser("report")
    rep.add_argument("path")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        print("Each budget: top choice agreeing with the reference / total variation distance to it.")
        for line in report_lines(args.path):
            print(line)


if __name__ == "__main__":
    sys.exit(main())
