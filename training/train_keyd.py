"""Train Keyd variants: Neptune design-B policy head with Elo-weighted policy loss.

Same frozen corpus, row order, D4 draws, seed and optimizer as Davi 8.1.0-8.1.3
(train_policy_ablation.py), so Davi_8.1.1_Bis (Neptune head, unweighted) and Davi_8.1.3_Bis
(Neptune head, linear weighting on the Dec 5 ladder) stay valid controls at three epochs. Only the
policy-loss weights change: each variant applies a keyd_weights function to the row offsets of one
ladder. The checkpoint kept is the one with the lowest held-out loss under the variant's own
weighting (weighted policy cross-entropy plus value BCE, the training objective).

The D4 orientation of a row cycles each epoch, so 24 epochs show every row in all eight
orientations three times: the training of Glub 6.3.0's network (Bis 8.0.0), best at its epoch 3.
The control regular-long (Davi 8.1.4 Bis) is Davi 8.1.0's recipe on that schedule: regular policy
head, no weighting, so its own weighting is the unweighted loss.

Usage: python train_keyd.py RUN --offsets DIR [--variants NAME ...] [--epochs N] [--rows N]
       [--validation-rows N]
"""
import argparse
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from compact_policy_rows import COMPACT
from keyd_weights import (FROZEN, OLD_GLUB, SCRATCH, effective_fraction, load_deviations, validation_deviations,
                          weights)
from paths import REPO
from policy_ablation_data import checked, load_rows, read_json, sha256, write_json
from visit_targets import load_labels
from train_policy_ablation import (BATCH, LEARNING_RATE, SEED, build_model, checkpoint, evaluate, event,
                                   export, tensorize, train_epoch)


@dataclass(frozen=True)
class Variant:
    name: str
    version: str
    weighting: str
    small: bool = True
    weighted: bool = True
    codename: str = "Keyd"
    trunk: tuple = ()  # plain conv trunk widths (train_policy_ablation.build_model); () = Davi's 64-128-256
    visits: str = ""  # tb_visit_runs names, comma-separated: visit-distribution policy targets (Mirage)
    require_full_visits: bool = False
    value_mix: float = 0.0  # Magnus: weight of the search's root q in the value target (0 = game result only)

    @property
    def engine(self):
        return f"Davi_{self.version}_{self.codename}"


VARIANTS = (
    Variant("linear", "9.0.0", "linear:1000:0.5:1.5"),
    Variant("sigmoid400", "9.1.0", "sigmoid:400"),
    Variant("sigmoid200", "9.1.1", "sigmoid:200"),
    Variant("sigmoid100", "9.1.2", "sigmoid:100"),
)
# Trained longer (--epochs 24): same method as 9.0.0, so a patch version.
LONG = (Variant("linear-long", "9.0.1", "linear:1000:0.5:1.5"),
        # Control for 9.0.1: Davi 8.1.0 (regular head, unweighted) on the 24-epoch schedule. Installed as
        # Davi_8.1.4_Bis (its run manifest keeps that label), renamed Davi_9.0.0_Knight on 2026-12-07.
        Variant("regular-long", "8.1.4", "none", small=False, weighted=False, codename="Bis"),
        # Davi 10 Lord: Knight's recipe with the policy head's parameters moved into the body, the small
        # head on a plain trunk twice as wide (128-256-512), as fast in the engine as Knight's network.
        Variant("wide2-long", "10.0.0", "none", small=True, weighted=False, codename="Lord", trunk=(128, 256, 512)),
        # Davi 11 Mirage: Lord's recipe exactly (rows, order, D4 draws, seed, schedule); only the policy
        # target of the rows relabelled by a 3200-visit Lord search (mirage-rec-1, ~10% of the rows)
        # is the root visit distribution instead of the played move.
        Variant("mirage", "11.0.0", "none", small=True, weighted=False, codename="Mirage", trunk=(128, 256, 512),
                visits="mirage-rec-1"),
        # Mirage 11.1: the same recipe with ~30% of the rows relabelled: the fresh replays (mirage-rec-1)
        # plus 2.1M old Glub self-play decisions searched from their own state (mirage-rec-glub).
        Variant("mirage30", "11.1.0", "none", small=True, weighted=False, codename="Mirage", trunk=(128, 256, 512),
                visits="mirage-rec-1,mirage-rec-glub"),
        # Mirage 11.2 extends the same visit run to about 60% corpus coverage.
        Variant("mirage60", "11.2.0", "none", small=True, weighted=False, codename="Mirage", trunk=(128, 256, 512),
                visits="mirage-rec-1,mirage-rec-glub"),
        Variant("mirage-full", "11.3.0", "none", small=True, weighted=False, codename="Mirage", trunk=(128, 256, 512),
                visits="mirage-rec-1,mirage-rec-glub,mirage-rec-scratch,mirage-rec-fresh-fill",
                require_full_visits=True),
        # Magnus (Davi 13 candidate): Mirage 11.3.0's recipe with the value target blended between the
        # game result and the 3200-visit root q of the same search that labels the policy.
        Variant("magnus50", "13.0.0", "none", small=True, weighted=False, codename="Magnus", trunk=(128, 256, 512),
                visits="mirage-rec-1,mirage-rec-glub,mirage-rec-scratch,mirage-rec-fresh-fill",
                require_full_visits=True, value_mix=0.5),
        Variant("magnus100", "13.0.1", "none", small=True, weighted=False, codename="Magnus", trunk=(128, 256, 512),
                visits="mirage-rec-1,mirage-rec-glub,mirage-rec-scratch,mirage-rec-fresh-fill",
                require_full_visits=True, value_mix=1.0))
BY_NAME = {v.name: v for v in VARIANTS + LONG}
FIRST_RUN = tuple(v.name for v in VARIANTS)


def recipe_variants(recipe):
    return [Variant(**{k: spec[k] for k in ("name", "version", "weighting", "small", "weighted")},
                    codename=spec.get("codename", "Keyd"), trunk=tuple(spec.get("trunk", ())),
                    visits=spec.get("visits", ""), require_full_visits=spec.get("require_full_visits", False),
                    value_mix=spec.get("value_mix", 0.0))
            for spec in recipe["variants"]]


@torch.inference_mode()
def per_row(model, rows, device):
    """Per-row policy cross-entropy and value BCE, shape (2, rows)."""
    model.eval()
    out = np.empty((2, len(rows)), dtype=np.float64)
    for begin in range(0, len(rows), 4096):
        block = rows[begin:begin + 4096]
        x, yv, yp = tensorize(block, device)
        policy, value = model(x)
        out[0, begin:begin + len(block)] = F.cross_entropy(policy, yp, reduction="none").cpu().numpy()
        out[1, begin:begin + len(block)] = F.binary_cross_entropy_with_logits(
            value, yv, reduction="none")[:, 0].cpu().numpy()
    return out


def own_weighting(model, rows, w, device):
    losses = per_row(model, rows, device)
    policy, value = float(np.average(losses[0], weights=w)), float(losses[1].mean())
    return {"policy_ce": policy, "value_loss": value, "combined_loss": policy + value}


def run_training(args, run):
    data = FROZEN
    frozen = read_json(data / "data-manifest.json")
    deviation, offsets = load_deviations(args.offsets)
    if offsets["frozen_split_sha256"] != frozen["split_sha256"] or len(deviation) != frozen["rows"]:
        raise ValueError("The row offsets were prepared for another split")
    train, val, _ = load_rows(OLD_GLUB, SCRATCH, data / "replays")
    with np.load(checked(data / "split.npz", frozen["split_sha256"])) as split:
        index = tuple(split[f"segment_{i}"] for i in range(len(train)))
    packed_meta = read_json(data / "compact-rows.json")
    if packed_meta["split_sha256"] != frozen["split_sha256"]:
        raise ValueError("Compact rows were prepared from a different training split")
    packed = np.load(checked(data / "compact-rows.npy", packed_meta["sha256"]))
    if packed.dtype != COMPACT or len(packed) != len(deviation):
        raise ValueError("Unexpected compact training array layout")
    validation = np.concatenate(val)
    validation_deviation = validation_deviations(val, checked(Path(offsets["ladder"]), offsets["ladder_sha256"]))
    if args.validation_rows:
        keep = np.sort(np.random.default_rng(SEED).choice(len(validation), args.validation_rows, replace=False))
        validation, validation_deviation = validation[keep], validation_deviation[keep]
    variants = [BY_NAME[name] for name in args.variants]
    variant_weights = {v: weights(deviation, v.weighting) for v in variants}
    validation_weights = {v: weights(validation_deviation, v.weighting).astype(np.float64) for v in variants}
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    budget = min(args.rows or len(deviation), len(deviation))
    labels = {}
    for v in variants:
        if v.visits:
            labels[v] = load_labels(v.visits, index).index(len(deviation))
            if v.require_full_visits and len(labels[v].rows) != len(deviation):
                raise ValueError(f"{v.name}: {len(deviation) - len(labels[v].rows)} training rows lack visit targets")
            print(f"{v.name}: {len(labels[v].rows)} rows with visit targets "
                  f"({100 * len(labels[v].rows) / len(deviation):.1f}% of training rows)", flush=True)
    recipe = {
        "source_commit": args.commit, "frozen_data_manifest_sha256": sha256(data / "data-manifest.json"),
        "offsets": str(args.offsets), "offsets_sha256": offsets["deviations_sha256"], "ladder": offsets["ladder"],
        "ladder_sha256": offsets["ladder_sha256"],
        "epochs": args.epochs, "train_rows_per_epoch": budget, "validation_rows": len(validation),
        "sampler": "same seeded shuffled rows and one D4 orientation per row per epoch (as Davi 8.1.x)",
        "seed": SEED, "batch": BATCH, "optimizer": "Adam", "lr": LEARNING_RATE,
        "precision": "float32 with TF32 enabled", "torch": torch.__version__,
        "checkpoint_selection": "lowest validation policy cross-entropy under the variant's own weighting "
                                "plus unweighted value BCE (the training objective)",
        "variants": [{k: value for k, value in vars(v).items() if k not in ("require_full_visits", "value_mix") or value} | {"trunk": list(v.trunk), "engine": v.engine,
                                "effective_sample_fraction": effective_fraction(variant_weights[v]),
                                **({"visit_target_rows": len(labels[v].rows), "visit_targets_sha256": labels[v].sha256()}
                                   if v in labels else {})}
                     for v in variants],
    }
    recipe_path = run / "run-manifest.json"
    if recipe_path.exists():
        if read_json(recipe_path) != recipe:
            raise ValueError("Run directory already uses a different experiment recipe")
    else:
        write_json(recipe_path, recipe)
    states = {}
    random.seed(SEED)
    for variant in variants:
        model = build_model(variant).to(device, memory_format=torch.channels_last)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=True)
        directory = run / variant.name
        directory.mkdir(exist_ok=True)
        last = directory / "last.pth"
        state = {"completed": 0, "best": None, "metrics": []}
        if last.exists():
            saved = torch.load(last, map_location=device, weights_only=True)
            model.load_state_dict(saved.pop("model"))
            optimizer.load_state_dict(saved.pop("optimizer"))
            state = saved
        states[variant] = model, optimizer, last, state
    event(run, "training_started", **recipe)
    total = args.epochs * len(variants)
    for epoch in range(1, args.epochs + 1):
        for number, variant in enumerate(variants):
            model, optimizer, last, state = states[variant]
            if state["completed"] >= epoch:
                continue
            started = time.monotonic()
            losses = train_epoch(model, optimizer, variant, train, index, variant_weights[variant], epoch, budget,
                                 run, device, packed, labels.get(variant))
            metrics = evaluate(model, validation, device)
            metrics["own_weighting"] = own_weighting(model, validation, validation_weights[variant], device)
            record = {"epoch": epoch, "validation": metrics, **losses, "seconds": time.monotonic() - started}
            score = metrics["own_weighting"]["combined_loss"]
            if not state["best"] or score < state["best"]["validation"]["own_weighting"]["combined_loss"]:
                state["best"] = record | {"weights": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
            state["completed"] = epoch
            state["metrics"].append(record)
            checkpoint(last, state | {"model": model.state_dict(), "optimizer": optimizer.state_dict()})
            write_json(last.parent / "metrics.json", state["metrics"])
            event(run, "epoch_complete", variant=variant.name, **record)
            done = (epoch - 1) * len(variants) + number + 1
            own = metrics["own_weighting"]
            print(f"PROGRESS {done}/{total} {variant.engine} epoch {epoch}: own-weighting policy CE "
                  f"{own['policy_ce']:.4f}, unweighted {metrics['all']['policy_ce']:.4f}, value loss "
                  f"{own['value_loss']:.4f}; best epoch {state['best']['epoch']}", flush=True)
    results = [export(run, variant, states[variant][3]["best"], validation, device) for variant in variants]
    write_json(run / "results.json", results)
    event(run, "training_complete", output=str(run / "results.json"), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--offsets", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=sorted(BY_NAME), default=list(FIRST_RUN))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--validation-rows", type=int)
    args = parser.parse_args()
    args.offsets = args.offsets.resolve()
    args.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "training"], cwd=REPO, text=True).strip():
        parser.error("Commit the training code first: the run records the source commit")
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    lock = run / "running.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        run_training(args, run)
    except InterruptedError:
        event(run, "stopped")
    finally:
        lock.unlink()
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
