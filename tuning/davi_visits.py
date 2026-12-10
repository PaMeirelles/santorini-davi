"""Client for the Davi visits build (engine/build/Davi_visits.exe) and its offline checks.

Protocol added on top of Bis 8.0.0 (nothing changes unless these are used):
  position <text> [actions a1 a2 ...]   a turn start, then actions already chosen this turn
  go maxvisits N                        stop at N root visits, inherited ones included
  go ... visits                         one "info visits" line per decision of the turn along
                                        the chosen line, then "info pv <actions>"
  turnactions <move text>               "turnactions a1 a2 ... next <position|won>" or "none"

Usage: python davi_visits.py check [--games 40] [--nodes 1500] [--exe VISITS.exe --ref-exe PLAIN.exe]
The visits build loads santorini_evaluator.pt from its own folder, so a copy of the exe next to
another network's weights records that network (Mirage: tuning/engines/lord_D, Lord 10.0.0 weights).
"""
from __future__ import annotations

import argparse
import json
import queue
import random
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
VISITS_EXE = HERE.parent / "engine/build/Davi_visits.exe"
MEDIATOR = Path("C:/Users/rafae/PycharmProjects/santoriniMediator")
BIS_EXE = MEDIATOR / "engines/Davi/Bis/8.0.0/Davi_8.0.0_Bis.exe"
SELFPLAY = MEDIATOR / "logs/clock/bis-8.0.0-selfplay-fair24-60s.jsonl"


@dataclass
class Child:
    action: int
    visits: int
    q: float
    prior: float      # -1 when the win check answered without searching
    proven: int       # +1 proven win for the side to move, -1 proven loss
    proof_dist: int


@dataclass
class Decision:
    step: int
    phase: int
    visits: int
    q: float
    proven: int
    proof_dist: int
    best: int
    source: str       # "search" or "wincheck"
    children: list[Child] = field(default_factory=list)


@dataclass
class SearchOutput:
    move: str
    pv: list[int]
    decisions: list[Decision]
    info: dict


def parse_visits(line: str) -> Decision:
    parts = line.split()
    head = dict(zip(parts[2:18:2], parts[3:19:2]))
    children = []
    for token in parts[parts.index("children") + 1:]:
        a, n, q, p, pr, d = token.split(":")
        children.append(Child(int(a), int(n), float(q), float(p), int(pr), int(d)))
    return Decision(int(head["step"]), int(head["phase"]), int(head["n"]), float(head["q"]),
                    int(head["proven"]), int(head["dist"]), int(head["best"]), head["source"], children)


class PositionRefused(RuntimeError):
    pass


class Engine:
    """stdout and stderr are read by threads into one queue: the engine reports refused
    commands only on stderr, and a client that waited on stdout alone would hang."""

    def __init__(self, exe=VISITS_EXE, options=None):
        exe = Path(exe)
        self.p = subprocess.Popen([str(exe)], cwd=str(exe.parent), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        self.q: queue.Queue = queue.Queue()
        self.errors: list[str] = []
        for stream, tag in ((self.p.stdout, "out"), (self.p.stderr, "err")):
            threading.Thread(target=self._pump, args=(stream, tag), daemon=True).start()
        for name, value in (options or {}).items():
            self.send(f"setoption name {name} value {value}")

    def send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def _pump(self, stream, tag):
        for line in stream:
            self.q.put((tag, line))
        self.q.put((tag, None))

    def _next(self, timeout=600):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError(f"engine silent for {timeout} s") from None

    def readline(self) -> str:
        """Next stdout line; stderr lines are kept in self.errors."""
        while True:
            tag, line = self._next()
            if line is None:
                if tag == "out":
                    raise RuntimeError("engine exited: " + "".join(self.errors[-20:]))
                continue
            if tag == "out":
                return line
            self.errors.append(line)

    def position(self, text: str, actions=()):
        """Raises PositionRefused (engine still usable) when the engine rejects the position."""
        self._position(f"position {text}" + (" actions " + " ".join(map(str, actions)) if actions else ""))

    def position_state(self, text: str, phase, active, origin, previous_build, prebuilt):
        """A mid-turn root from a corpus row's turn context; raises PositionRefused like position."""
        self._position(f"positionstate {text} {phase} {active} {origin} {previous_build} {int(prebuilt)}")

    def _position(self, command):
        self.send(command)
        while True:
            tag, line = self._next()
            if line is None:
                if tag == "out":
                    raise RuntimeError("engine exited: " + "".join(self.errors[-20:]))
                continue
            if tag == "err":
                self.errors.append(line)
                if line.startswith("Error"):
                    raise PositionRefused(line.strip())
                continue
            if line.startswith("Position set"):
                return
            raise RuntimeError(f"position refused: {line!r}")

    def go(self, *, maxvisits=None, maxnodes=None, visits=True, extra="score nodes reused") -> SearchOutput:
        cmd = "go " + extra
        if maxvisits is not None:
            cmd += f" maxvisits {maxvisits}"
        if maxnodes is not None:
            cmd += f" maxnodes {maxnodes}"
        if visits:
            cmd += " visits"
        self.send(cmd)
        info, decisions, pv = {}, [], []
        while True:
            line = self.readline()
            if line.startswith("info visits"):
                decisions.append(parse_visits(line))
            elif line.startswith("info pv"):
                pv = [int(x) for x in line.split()[2:]]
            elif line.startswith("info"):
                parts = line.split()
                info[parts[1]] = int(parts[2])
            elif line.startswith("bestmove"):
                return SearchOutput(line.split(maxsplit=1)[1].strip(), pv, decisions, info)

    def turnactions(self, move: str):
        self.send(f"turnactions {move}")
        parts = self.readline().split()
        if parts[1] == "none":
            return None, None
        i = parts.index("next")
        return [int(x) for x in parts[1:i]], parts[i + 1]

    def turnfromactions(self, actions):
        """(actions used, next position or "won") applying actions from the turn start, or (None, None)."""
        self.send("turnfromactions " + " ".join(map(str, actions)))
        parts = self.readline().split()
        if parts[1] == "none":
            return None, None
        return int(parts[1]), parts[3]

    def newgame(self):
        self.send("newgame")

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def load_games(path=SELFPLAY, limit=None):
    games = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("moves"):
                games.append(row)
    return games[:limit] if limit else games


def check(args):
    games = load_games()
    random.Random(7).shuffle(games)
    eng = Engine(args.exe)
    failures = []

    # 1. turnactions replays whole games: every move maps to actions, positions chain, and
    #    games won on the board end in "won".
    replayed = moves = 0
    for game in games[:args.replay_games]:
        pos = game["position"]
        for ply, move in enumerate(game["moves"]):
            eng.position(pos)
            actions, nxt = eng.turnactions(move)
            moves += 1
            if actions is None:
                failures.append(f"turnactions none: game {game['match_id']} ply {ply} {move}")
                break
            if nxt == "won":
                if ply != len(game["moves"]) - 1:
                    failures.append(f"won before the end: game {game['match_id']} ply {ply}")
                break
            pos = nxt
        replayed += 1
    print(f"turnactions: {replayed} games, {moves} moves replayed")

    # 2. With the new options unused, play matches Bis 8.0.0 move for move along real game
    #    sequences (one engine per side, tree reuse on, as in a match).
    bis = {s: Engine(args.ref_exe) for s in (0, 1)}
    vis = {s: Engine(args.exe) for s in (0, 1)}
    compared = 0
    for game in games[:args.games]:
        for e in (*bis.values(), *vis.values()):
            e.newgame()
        pos = game["position"]
        for ply, move in enumerate(game["moves"][:args.plies]):
            side = ply % 2
            outs = []
            for e in (bis[side], vis[side]):
                e.position(pos)
                outs.append(e.go(maxnodes=args.nodes, visits=False))
            a, b = outs
            compared += 1
            if (a.move, a.info) != (b.move, b.info):
                failures.append(f"differs from Bis: game {game['match_id']} ply {ply}: {a.move} {a.info} vs {b.move} {b.info}")
            eng.position(pos)
            actions, nxt = eng.turnactions(move)
            if nxt in (None, "won"):
                break
            pos = nxt
    for e in (*bis.values(), *vis.values()):
        e.close()
    print(f"identical to {Path(args.ref_exe).name}: {compared} searches compared")

    # 3. Visit dumps: an expanded node has 1 + its children's visits; the chosen line is
    #    followed; a later decision of the same turn inherits exactly its node's visits.
    eng.close()
    eng = Engine(args.exe)
    dumps = reuse_checks = 0
    for game in games[:args.games]:
        pos = game["position"]
        for ply, move in enumerate(game["moves"][:args.plies]):
            eng.newgame()
            eng.position(pos)
            out = eng.go(maxvisits=args.nodes)
            dumps += 1
            for d in out.decisions:
                if d.source == "search" and d.visits != 1 + sum(c.visits for c in d.children):
                    failures.append(f"visit sum: game {game['match_id']} ply {ply} step {d.step}")
            if [d.best for d in out.decisions] != out.pv[:len(out.decisions)]:
                failures.append(f"best != pv: game {game['match_id']} ply {ply}")
            if len(out.decisions) > 1 and out.decisions[0].source == "search":
                first = out.decisions[0]
                chosen = next(c for c in first.children if c.action == first.best)
                if not chosen.proven:
                    eng.position(pos, [first.best])
                    sub = eng.go(maxvisits=args.nodes)
                    reuse_checks += 1
                    if sub.info.get("reused") != chosen.visits:
                        failures.append(f"mid-turn reuse: game {game['match_id']} ply {ply}: "
                                        f"{sub.info.get('reused')} vs {chosen.visits}")
                    if sub.decisions and sub.decisions[0].visits < args.nodes and not sub.decisions[0].proven:
                        failures.append(f"maxvisits not reached: game {game['match_id']} ply {ply}")
            eng.position(pos)
            actions, nxt = eng.turnactions(move)
            if nxt in (None, "won"):
                break
            pos = nxt
    eng.close()
    print(f"visit dumps: {dumps} searches, {reuse_checks} mid-turn reuse checks")
    print(f"{len(failures)} failures")
    for f in failures[:30]:
        print("  " + f)
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--games", type=int, default=6)
    c.add_argument("--plies", type=int, default=12)
    c.add_argument("--nodes", type=int, default=1500)
    c.add_argument("--replay-games", type=int, default=400)
    c.add_argument("--exe", default=str(VISITS_EXE), help="visits build (weights from its folder)")
    c.add_argument("--ref-exe", default=str(BIS_EXE), help="plain engine it must match move for move")
    args = ap.parse_args()
    raise SystemExit(check(args))


if __name__ == "__main__":
    main()
