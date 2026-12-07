"""Matched validation for Keyd: every network scored under every weighting.

A weighted network trains on a reweighted corpus, so plain validation cross-entropy measures it on a
distribution it was told to ignore. Here each held-out row gets its mover's offset on the run's ladder
(the same rule as the training rows), and each network's per-row policy cross-entropy is averaged
under each weighting: the network trained with weighting W should be best under W if its training
did what it was meant to.

Usage: python keyd_crossval.py RUN
"""
from pathlib import Path
import sys

import numpy as np
import torch

from keyd_weights import FROZEN, OLD_GLUB, SCRATCH, validation_deviations, weights
from policy_ablation_data import checked, load_rows, read_json, sha256, write_json
from train_keyd import per_row, recipe_variants
from train_policy_ablation import VARIANTS as BIS_VARIANTS
from train_policy_ablation import build_model

SPECS = ("none", "linear:1000:0.5:1.5", "sigmoid:400", "sigmoid:200", "sigmoid:100")


def validation_rows(ladder):
    _, val, _ = load_rows(OLD_GLUB, SCRATCH, FROZEN / "replays")
    return np.concatenate(val), validation_deviations(val, ladder)


def main():
    run = Path(sys.argv[1]).resolve()
    recipe = read_json(run / "run-manifest.json")
    ladder = checked(Path(recipe["ladder"]), recipe["ladder_sha256"])
    rows, deviation = validation_rows(ladder)
    masks = {spec: weights(deviation, spec).astype(np.float64) for spec in SPECS}
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Codex's 8.1.x controls store their final weights as "model"; Keyd runs keep the best epoch.
    networks = [("Davi_8.1.1_Bis", "none", BIS_VARIANTS[1], FROZEN / "training" / "small" / "last.pth", "model"),
                ("Davi_8.1.3_Bis", "linear, Dec 5 ladder", BIS_VARIANTS[3], FROZEN / "training" / "small-elo" / "last.pth",
                 "model")]
    networks += [(v.engine, v.weighting, v, run / v.name / "last.pth", "best") for v in recipe_variants(recipe)]
    print(f"{len(rows)} held-out rows, offsets from {ladder.parents[1].name}; weighted means of each network's "
          f"per-row policy cross-entropy (value loss in brackets)")
    results = []
    for engine, trained, variant, last, kept in networks:
        state = torch.load(last, map_location="cpu", weights_only=True)
        model = build_model(variant).to(device, memory_format=torch.channels_last)
        model.load_state_dict(state["model"] if kept == "model" else state["best"]["weights"])
        losses = per_row(model, rows, device)
        scores = {spec: [float(np.average(losses[0], weights=w)), float(np.average(losses[1], weights=w))]
                  for spec, w in masks.items()}
        results.append({"engine": engine, "trained_with": trained, "checkpoint_sha256": sha256(last),
                        "checkpoint_epoch": state["completed"], "policy_ce_and_value_loss_by_weighting": scores})
        print(f"{engine} ({trained}): " + "; ".join(
            f"under {spec} {ce:.4f} [{value:.4f}]" for spec, (ce, value) in scores.items()), flush=True)
    write_json(run / "matched-validation.json", {"ladder": str(ladder), "ladder_sha256": recipe["ladder_sha256"],
                                                 "rows": len(rows), "specs": list(SPECS), "results": results})


if __name__ == "__main__":
    main()
