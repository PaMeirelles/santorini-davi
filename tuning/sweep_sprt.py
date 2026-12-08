"""Sweeps-only SPRT for a node match: only start pairs that one engine won with both colours count.

Each start is played twice with colours swapped. A pair is a sweep for A, a sweep for B, or split.
Splits are dropped; the sweeps are a binomial test of A's sweep share s: H0 s = 0.5 against
H1 s = S1 (Wald's SPRT, bounds from alpha and beta).

Calibration of S1, from the two matches before it (flat 3000, same positions): Knight vs Bis 8.0.0
+30 pair Elo with 61.5% of sweeps; 9.0.1 Keyd vs Bis +27 with 60.5%. That is about 0.38 sweep-share
points per Elo, so the default S1 0.575 is about +20 Elo on the usual pair scale.

Usage:
  python sweep_sprt.py run JSONL A B [--s1 0.575] [--alpha 0.05] [--beta 0.05] [--every 60] -- NODEMATCH COMMAND...
      runs the command, checks JSONL every --every seconds, and stops the match at a verdict
  python sweep_sprt.py report JSONL A B [--s1 ...]   prints the current state
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from collections import defaultdict
from pathlib import Path


def count(path, a):
    pairs = defaultdict(list)
    games = 0
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                g = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line still being written
            if g.get("result") is None:
                continue
            games += 1
            a_gray = g["gray"] == a
            pairs[(g["position"], tuple(g["gods"]))].append((a_gray, (g["result"] > 0) == a_gray))
    full = [v for v in pairs.values() if len(v) == 2 and v[0][0] != v[1][0]]
    a_sweeps = sum(all(won for _, won in v) for v in full)
    b_sweeps = sum(not any(won for _, won in v) for v in full)
    return games, len(full), a_sweeps, b_sweeps


def state(path, a, b, s1, alpha, beta):
    games, pairs, wa, wb = count(path, a)
    llr = wa * math.log(s1 / 0.5) + wb * math.log((1 - s1) / 0.5)
    lower, upper = math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)
    n = wa + wb
    share = wa / n if n else 0.5
    half = 1.96 * math.sqrt(share * (1 - share) / n) if n else 0.5
    verdict = "H1 accepted" if llr >= upper else "H0 accepted" if llr <= lower else "continue"
    text = (f"[{games} games] {a} vs {b}: {pairs} complete pairs, sweeps {wa}-{wb}, split {pairs - n}; "
            f"sweep share {100 * share:.1f}% [{100 * (share - half):.0f}, {100 * (share + half):.0f}]; "
            f"LLR {llr:+.2f} [{lower:.2f}, {upper:.2f}] {verdict}")
    return verdict, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "report"))
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--s1", type=float, default=0.575)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--every", type=float, default=60)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    check = lambda: state(args.jsonl, args.a, args.b, args.s1, args.alpha, args.beta)  # noqa: E731
    if args.mode == "report":
        print(check()[1])
        return
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    match = subprocess.Popen(command)
    shown = None
    try:
        while match.poll() is None:
            time.sleep(args.every)
            verdict, text = check()
            if text != shown:
                print(text, flush=True)
                shown = text
            if verdict != "continue":
                print(f"Sweeps SPRT: {verdict}; stopping the match", flush=True)
                break
    finally:
        if match.poll() is None:
            subprocess.run(["taskkill", "/PID", str(match.pid), "/T", "/F"], capture_output=True)
    print(check()[1], flush=True)


if __name__ == "__main__":
    main()
