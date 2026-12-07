"""Keyd networks on the Davi 8.1.x elite panel: held-out games where both engine-god aspects are in
the top quarter of their god on the Dec 5 ladder (evaluate_policy_elite.py's rule).

Rebuilds the panel without touching the frozen run, checks every segment against the stored
elite-panel.json hashes, evaluates each variant's kept checkpoint (the exported network),
prints them under the stored 8.1.x results and writes RUN/elite-results.json.

Usage: python keyd_elite.py RUN
"""
from hashlib import sha256 as digest
from pathlib import Path
import sys

import numpy as np
import torch

from evaluate_policy_elite import elite_ratings
from keyd_weights import FROZEN, OLD_GLUB, SCRATCH
from paths import MEDIATOR
from policy_ablation_data import (canonical_engine, checked, fresh_pairs, load_rows, new_pairs, old_pairs, read_json,
                                  sha256, write_json)
from train_keyd import recipe_variants
from train_policy_ablation import build_model, evaluate

PANEL = FROZEN / "training" / "elite-panel.json"


def panel_rows():
    data = read_json(FROZEN / "data-manifest.json")
    stored = read_json(PANEL)
    elite, _ = elite_ratings(read_json(checked(Path(data["ladder"]), data["ladder_sha256"])))
    fresh = FROZEN / "replays"
    _, val, _ = load_rows(OLD_GLUB, SCRATCH, fresh)
    pairs = (old_pairs(OLD_GLUB / "data/glub-61-corpus"), new_pairs(SCRATCH, MEDIATOR),
             fresh_pairs(fresh, data["fresh_replay_manifest"]["files"]["games.jsonl"]))
    selected = []
    for rows, games, segment in zip(val, pairs, stored["segments"], strict=True):
        ids = [game for game, engines, gods in games
               if all((canonical_engine(name), god) in elite for name, god in zip(engines, gods, strict=True))]
        mask = np.isin(rows["game"], ids)
        if digest(np.packbits(mask)).hexdigest() != segment["selected_indices_sha256"]:
            raise ValueError("The rebuilt elite panel differs from the stored one")
        selected.append(rows[mask])
    return np.concatenate(selected)


def line(label, m):
    return (f"{label}: elite policy CE {m['policy_ce']:.4f}, policy accuracy {100 * m['policy_accuracy']:.2f}%, "
            f"value loss {m['value_loss']:.4f}")


def main():
    run = Path(sys.argv[1]).resolve()
    rows = panel_rows()
    print(f"Elite panel: {len(rows)} held-out rows (Dec 5 ladder, both aspects top quarter of their god)")
    for r in read_json(FROZEN / "training" / "elite-results.json"):
        print(line(f"{r['engine']} {r['variant']}", r["validation"]["elite"]))
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    results = []
    for variant in recipe_variants(read_json(run / "run-manifest.json")):
        last = run / variant.name / "last.pth"
        state = torch.load(last, map_location="cpu", weights_only=True)
        model = build_model(variant).to(device, memory_format=torch.channels_last)
        model.load_state_dict(state["best"]["weights"])
        metrics = evaluate(model, rows, device)["all"]
        results.append({"engine": variant.engine, "variant": variant.name, "weighting": variant.weighting,
                        "checkpoint_epoch": state["best"]["epoch"], "checkpoint_sha256": sha256(last), "elite": metrics})
        print(line(f"{variant.engine} {variant.weighting}", metrics), flush=True)
    write_json(run / "elite-results.json", {"panel": str(PANEL), "panel_sha256": sha256(PANEL), "results": results})


if __name__ == "__main__":
    main()
