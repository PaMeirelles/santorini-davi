"""Offline check of Davi tree reuse (setoption reuse) along real game sequences.

Games: Hope 7.0.0 self-play at --nodes from the first --games base positions of the Glub
sensitivity run, played to the end with the mediator's board (moves applied by text).
Per game position, three searches:
  fresh  the game itself (Hope at --nodes, a new tree every move)
  reuse  Davi_reuse.exe with reuse 1 at --nodes new evaluations; one process per side, fed
         only its own side's positions in order, as in a match
  ref    Hope at --ref-mult x --nodes, a new tree (the reference move)
Also checks that reuse 0 reproduces Hope move for move on the first positions.
Usage: python reuse_bench.py games --out runs/reuse-games-3000.jsonl [--games 100]
       python reuse_bench.py bench --games-file runs/reuse-games-3000.jsonl --out runs/reuse-bench-3000.jsonl
       python reuse_bench.py report runs/reuse-bench-3000.jsonl
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Queue

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "C:/Users/rafae/PycharmProjects/santoriniMediator")
from game.board import Board, MOVE_CLASSES  # noqa: E402

SOURCE = Path("C:/Users/rafae/CLionProjects/santorini-davi-explore/tuning/runs/sens-glub-3000.jsonl")
HOPE = "C:/Users/rafae/CLionProjects/santorini-davi-hope/engine/build/Davi_hope.exe"
REUSE = str(HERE.parent / "engine/build/Davi_reuse.exe")
MAX_PLIES = 120


class Engine:
    def __init__(self, exe, options=None):
        self.p = subprocess.Popen([exe], cwd=str(Path(exe).parent), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        for name, value in (options or {}).items():
            self.send(f"setoption name {name} value {value}")

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def search(self, position, nodes):
        self.send(f"position {position}")
        t = time.perf_counter()
        self.send(f"go depth {nodes} score nodes reused")
        info = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            parts = line.split()
            if line.startswith("info") and len(parts) == 3:
                info[parts[1]] = int(parts[2])
            elif line.startswith("bestmove"):
                info["move"] = line.split(maxsplit=1)[1].strip()
                info["secs"] = round(time.perf_counter() - t, 3)
                return info

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def start_positions(n):
    seen = {}
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["variant"] == "base":
            seen[r["pi"]] = r["position"]
    return [seen[k] for k in sorted(seen)][:n]


def play(position, engine, nodes):
    board = Board(position)
    positions, moves = [], []
    while board.check_state() == 0 and len(moves) < MAX_PLIES:
        positions.append(board.position_to_text())
        move = engine.search(positions[-1], nodes)["move"]
        god = board.gods[0] if board.turn == 1 else board.gods[1]
        board.make_move(MOVE_CLASSES[god].from_text(move))
        moves.append(move)
    return positions, moves, board.check_state()


def parallel(tasks, workers, fn):
    q = Queue()
    for t in tasks:
        q.put(t)
    lock = threading.Lock()

    def worker():
        state = {}
        try:
            while True:
                try:
                    t = q.get_nowait()
                except Exception:
                    return
                fn(t, state, lock)
        finally:
            for e in state.values():
                e.close()

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def games(args):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["gi"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    tasks = [(gi, p) for gi, p in enumerate(start_positions(args.games)) if gi not in done]
    print(f"{len(tasks)} games", flush=True)

    def fn(task, state, lock):
        gi, pos = task
        if "hope" not in state:
            state["hope"] = Engine(HOPE)
        positions, moves, result = play(pos, state["hope"], args.nodes)
        rec = {"gi": gi, "nodes": args.nodes, "positions": positions, "moves": moves, "result": result}
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    parallel(tasks, args.workers, fn)


def bench(args):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["gi"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    tasks = [json.loads(l) for l in Path(args.games_file).read_text(encoding="utf-8").splitlines()]
    tasks = [g for g in tasks if g["gi"] not in done]
    print(f"{len(tasks)} games", flush=True)
    ref_nodes = args.nodes * args.ref_mult

    def fn(game, state, lock):
        if "ref" not in state:
            state["ref"] = Engine(HOPE)
            state["off"] = Engine(REUSE, {"reuse": 0})
        sides = [Engine(REUSE, {"reuse": 1}), Engine(REUSE, {"reuse": 1})]
        rows = []
        try:
            for ply, pos in enumerate(game["positions"]):
                r = sides[ply % 2].search(pos, args.nodes)
                ref = state["ref"].search(pos, ref_nodes)
                row = {"ply": ply, "fresh": game["moves"][ply], "reuse": r["move"], "reused": r.get("reused", 0),
                       "reuse_score": r.get("score"), "ref": ref["move"], "reuse_secs": r["secs"]}
                if ply < args.off_check:
                    row["off"] = state["off"].search(pos, args.nodes)["move"]
                rows.append(row)
        finally:
            for e in sides:
                e.close()
        rec = {"gi": game["gi"], "nodes": args.nodes, "ref_nodes": ref_nodes, "rows": rows}
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    parallel(tasks, args.workers, fn)


def report(path):
    recs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]
    nodes = recs[0]["nodes"]
    rows = [(r["gi"], row) for r in recs for row in r["rows"]]
    later = [row for _, row in rows if row["ply"] >= 2]  # each side's first search has nothing to reuse
    off = [row for _, row in rows if "off" in row]
    print(f"{len(recs)} games, {len(rows)} positions, {nodes} nodes, ref {recs[0]['ref_nodes']}")
    print(f"reuse 0 = Hope: {sum(r['off'] == r['fresh'] for r in off)}/{len(off)}")
    first = [row for _, row in rows if row["ply"] < 2]
    print(f"first search per side, reuse = fresh: {sum(r['reuse'] == r['fresh'] for r in first)}/{len(first)}")
    hits = [r for r in later if r["reused"] > 0]
    print(f"later positions {len(later)}: tree found {len(hits)} ({100 * len(hits) / len(later):.1f}%), "
          f"mean inherited visits {sum(r['reused'] for r in later) / len(later):.0f} "
          f"({100 * sum(r['reused'] for r in later) / len(later) / nodes:.1f}% of the budget)")
    for name in ("fresh", "reuse"):
        agree = sum(r[name] == r["ref"] for r in later)
        print(f"  {name}: same move as ref {agree}/{len(later)} ({100 * agree / len(later):.1f}%)")
    diff = [r for r in later if r["fresh"] != r["reuse"]]
    fr = sum(r["fresh"] == r["ref"] for r in diff)
    ru = sum(r["reuse"] == r["ref"] for r in diff)
    print(f"  fresh and reuse differ on {len(diff)}: ref sides with fresh {fr}, with reuse {ru}, neither {len(diff) - fr - ru}")
    print(f"  reuse time {sum(r['reuse_secs'] for r in later):.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["games", "bench", "report"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--games-file")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--nodes", type=int, default=3000)
    ap.add_argument("--ref-mult", type=int, default=4)
    ap.add_argument("--off-check", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"games": games, "bench": bench, "report": lambda x: report(x.path)}[a.cmd](a)
