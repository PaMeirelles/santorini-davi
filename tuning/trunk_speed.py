"""Engine speed of Davi networks with larger plain trunks.

Each network is timed two ways:
  engine   Bis 8.0.0's executable (the binary every Davi 8/9 engine uses) searching real positions
           at a fixed number of new evaluations; evaluations per second over all positions
  forward  the bare TorchScript network on the GPU at batch 16 (Davi's leaf batch), ms per batch

Networks: the two trained references (Knight: Bis's regular head and trunk, registered as
Davi_8.1.4_Bis; 9.0.1 Keyd: small head), the same two shapes untrained, and the small head on
wider or deeper plain trunks, untrained (speed does not depend on the weights; the untrained
references show how much the tree shape of a trained network changes it). Candidates take turns
in every round so a busy GPU slows them alike.

Usage: python trunk_speed.py OUT.json [--positions 40] [--nodes 3000] [--rounds 2]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))
from train_keyd import Variant  # noqa: E402
from train_policy_ablation import INPUT_PLANES, build_model  # noqa: E402

MEDIATOR = Path("C:/Users/rafae/PycharmProjects/santoriniMediator")
SOURCE = Path("C:/Users/rafae/CLionProjects/santorini-davi-explore/tuning/runs/sens-glub-3000.jsonl")
TRAINED = {"knight": "Davi_8.1.4_Bis", "keyd-9.0.1": "Davi_9.0.1_Keyd"}
SHAPES = {  # name: (small head, trunk widths)
    "knight-untrained": (False, (64, 128, 256)),
    "small-untrained": (True, (64, 128, 256)),
    "deep4": (True, (64, 128, 256, 256)),
    "deep5": (True, (64, 128, 256, 256, 256)),
    "deep6": (True, (64, 128, 256, 256, 256, 256)),
    "wide1.5": (True, (96, 192, 384)),
    "wide2": (True, (128, 256, 512)),
    "matched": (True, (128, 256, 512, 512)),  # about Knight's 4.6M parameters, all but the heads in the trunk
}


def macs(model):
    """Multiply-adds per position on the 5x5 board (3x3 convolutions keep 5x5)."""
    total = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            total += m.weight.numel() * 25
        elif isinstance(m, nn.Linear):
            total += m.weight.numel()
    return total


def count(module):
    return sum(p.numel() for p in module.parameters())


def describe(model):
    return {"parameters": count(model), "trunk_parameters": count(model.shared_conv),
            "policy_parameters": count(model.policy_head), "value_parameters": count(model.value_head),
            "macs": macs(model)}


def prepare(root, name, exe):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exe, folder / "davi.exe")
    target = folder / "santorini_evaluator.pt"
    if name in TRAINED:
        entry = json.loads((MEDIATOR / "engines/registry.json").read_text())["engines"][TRAINED[name]]
        shutil.copyfile((MEDIATOR / "engines" / entry["path"]).parent / target.name, target)
        model = torch.jit.load(str(target), map_location="cpu").eval()
        info = {"parameters": count(model), "macs": None, "engine": TRAINED[name]}
    else:
        small, trunk = SHAPES[name]
        net = build_model(Variant(name, "0", "none", small=small, weighted=False, trunk=trunk)).eval()
        with torch.inference_mode():
            torch.jit.trace(net, torch.zeros(1, INPUT_PLANES, 5, 5)).save(str(target))
        info = describe(net) | {"trunk": list(trunk), "small_head": small}
    return folder, info


def forward_ms(path, batch=16, warm=50, steps=500):
    model = torch.jit.load(str(path), map_location="cuda").eval()
    x = torch.randn(batch, INPUT_PLANES, 5, 5, device="cuda")
    with torch.inference_mode():
        for _ in range(warm):
            model(x)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            model(x)
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000 / steps
    del model
    torch.cuda.empty_cache()
    return elapsed


def engine_seconds(folder, positions, nodes, warm=2):
    p = subprocess.Popen([str(folder / "davi.exe")], cwd=str(folder), stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def search(position):
        p.stdin.write(f"position {position}\ngo depth {nodes} score nodes reused\n")
        p.stdin.flush()
        searched = None
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError(f"{folder.name}: engine exited")
            parts = line.split()
            if line.startswith("info") and len(parts) == 3 and parts[1] == "nodes":
                searched = int(parts[2])
            elif line.startswith("bestmove"):
                return searched

    try:
        for position in positions[:warm]:
            search(position)
        start = time.perf_counter()
        searched = [search(position) for position in positions]
        return time.perf_counter() - start, searched
    finally:
        p.stdin.write("quit\n")
        p.stdin.flush()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--positions", type=int, default=40)
    ap.add_argument("--nodes", type=int, default=3000)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--only", nargs="+", help="time only these networks")
    args = ap.parse_args()
    seen = {}
    for line in SOURCE.open(encoding="utf-8"):
        row = json.loads(line)
        seen.setdefault(row["pi"], row["position"])
    positions = [seen[k] for k in sorted(seen)][:args.positions]
    registry = json.loads((MEDIATOR / "engines/registry.json").read_text())["engines"]
    exe = MEDIATOR / "engines" / registry["Davi_8.0.0_Bis"]["path"]
    root = args.out.resolve().parent / (args.out.stem + "-engines")
    names = args.only or [*TRAINED, *SHAPES]
    nets = {name: prepare(root, name, exe) for name in names}
    results = {name: info | {"forward_ms": [], "engine_seconds": []} for name, (_, info) in nets.items()}
    for round_ in range(args.rounds):
        for name, (folder, _) in nets.items():
            results[name]["forward_ms"].append(forward_ms(folder / "santorini_evaluator.pt"))
            seconds, searched = engine_seconds(folder, positions, args.nodes)
            results[name]["engine_seconds"].append(seconds)
            results[name]["evaluations"] = sum(s or args.nodes for s in searched)
            print(f"round {round_ + 1} {name}: forward {results[name]['forward_ms'][-1]:.3f} ms, engine "
                  f"{results[name]['evaluations'] / seconds:,.0f} evaluations/s", flush=True)
    base = results.get("knight")
    for name, r in results.items():
        r["evaluations_per_second"] = r["evaluations"] / (sum(r["engine_seconds"]) / len(r["engine_seconds"]))
        if base:
            r["speed_vs_knight"] = r["evaluations_per_second"] / (
                base["evaluations"] / (sum(base["engine_seconds"]) / len(base["engine_seconds"])))
    args.out.write_text(json.dumps({"positions": len(positions), "nodes": args.nodes, "rounds": args.rounds,
                                    "source": str(SOURCE), "executable": str(exe), "networks": results}, indent=1))
    for name, r in results.items():
        size = f"{r['parameters'] / 1e6:.2f}M parameters" + (f", {r['macs'] / 1e6:.1f}M MACs" if r.get("macs") else "")
        print(f"{name}: {size}; forward {min(r['forward_ms']):.3f} ms; "
              f"{r['evaluations_per_second']:,.0f} evaluations/s"
              + (f" ({100 * r['speed_vs_knight']:.0f}% of Knight)" if "speed_vs_knight" in r else ""))


if __name__ == "__main__":
    main()
