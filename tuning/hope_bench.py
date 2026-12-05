"""Offline check of Davi 7.0.0 Hope (MCTS-Solver + this-turn win check) at fixed nodes.

Positions: the 400 base positions of the Glub sensitivity run (sens-glub-3000.jsonl).
Configs (one engine process per config and worker, options set before every search):
  glub  Meteor c1.4 exe = Davi 6.3.0 Glub (reference)
  off   Hope exe, solver 0 win_check 0 (must equal glub move for move, score for score)
  on    Hope exe, defaults (solver 1 win_check 1)
Usage: python hope_bench.py --out runs/hope-bench-3000.jsonl [--positions 400] [--workers 2]
       python hope_bench.py --report runs/hope-bench-3000.jsonl
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path
from queue import Queue

HERE = Path(__file__).resolve().parent
SOURCE = Path("C:/Users/rafae/CLionProjects/santorini-davi-explore/tuning/runs/sens-glub-3000.jsonl")
METEOR = "C:/Users/rafae/PycharmProjects/santoriniMediator/engines/Davi/Meteor/study/Davi_7.0.0_Meteor_c1.4.exe"
HOPE = str(HERE.parent / "engine/build/Davi_hope.exe")
CONFIGS = {
    "glub": (METEOR, {}),
    "off": (HOPE, {"solver": 0, "win_check": 0}),
    "on": (HOPE, {"solver": 1, "win_check": 1}),
}


class Engine:
    def __init__(self, exe):
        self.p = subprocess.Popen([exe], cwd=str(Path(exe).parent), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def search(self, position, nodes, options):
        for name, value in options.items():
            self.send(f"setoption name {name} value {value}")
        self.send(f"position {position}")
        t = time.perf_counter()
        self.send(f"go depth {nodes} score nodes")
        score = searched = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            line = line.strip()
            if line.startswith("info score"):
                score = int(line.split()[2])
            elif line.startswith("info nodes"):
                searched = int(line.split()[2])
            elif line.startswith("bestmove"):
                return line.split(maxsplit=1)[1], score, searched, time.perf_counter() - t

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def positions(n):
    seen = {}
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["variant"] == "base":
            seen[r["pi"]] = r["position"]
    return [seen[k] for k in sorted(seen)][:n]


def run(args):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["config"], r["pi"]))
    tasks = Queue()
    for pi, pos in enumerate(positions(args.positions)):
        for cfg in args.configs:
            if (cfg, pi) not in done:
                tasks.put((cfg, pi, pos))
    print(f"{tasks.qsize()} searches, {args.workers} workers", flush=True)
    lock = threading.Lock()

    def worker():
        engines = {}
        try:
            while True:
                try:
                    cfg, pi, pos = tasks.get_nowait()
                except Exception:
                    return
                exe, opts = CONFIGS[cfg]
                if cfg not in engines:
                    engines[cfg] = Engine(exe)
                move, score, searched, secs = engines[cfg].search(pos, args.nodes, opts)
                rec = {"config": cfg, "pi": pi, "position": pos, "nodes": args.nodes, "searched": searched,
                       "move": move, "score": score, "secs": round(secs, 3)}
                with lock, out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
        finally:
            for e in engines.values():
                e.close()

    threads = [threading.Thread(target=worker) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def report(path):
    by = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        by.setdefault(r["config"], {})[r["pi"]] = r
    g, off, on = by.get("glub", {}), by.get("off", {}), by.get("on", {})
    common = [pi for pi in g if pi in off]
    same = sum(g[pi]["move"] == off[pi]["move"] and g[pi]["score"] == off[pi]["score"] for pi in common)
    print(f"off vs glub: {same}/{len(common)} identical (move and score)")
    common = sorted(pi for pi in on if pi in off)
    changed = [pi for pi in common if on[pi]["move"] != off[pi]["move"]]
    proven = [pi for pi in common if abs(on[pi]["score"]) >= 9000]
    early = [pi for pi in common if on[pi]["searched"] < off[pi]["searched"]]
    print(f"on vs off: {len(common)} positions, move changed {len(changed)}, "
          f"proven score {len(proven)}, stopped early {len(early)}")
    print(f"time: off {sum(off[pi]['secs'] for pi in common):.0f} s, on {sum(on[pi]['secs'] for pi in common):.0f} s")
    for pi in changed:
        print(f"  pi={pi} off {off[pi]['move']} {off[pi]['score']} -> on {on[pi]['move']} {on[pi]['score']}"
              f" ({on[pi]['searched']} nodes)  {on[pi]['position']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--report")
    ap.add_argument("--nodes", type=int, default=3000)
    ap.add_argument("--positions", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--configs", nargs="+", default=["glub", "off", "on"])
    a = ap.parse_args()
    report(a.report) if a.report else run(a)
