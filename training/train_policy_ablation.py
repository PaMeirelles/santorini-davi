"""Train the four Bis policy-head/Elo combinations on the same frozen corpus."""
import argparse
import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compact_policy_rows import COMPACT, oriented
from network import SantoriniZeroNet
from paths import MEDIATOR, REPO
from policy_ablation_data import checked, load_rows, prepare, read_json, sha256, write_json


SEED = 42
BATCH = 256
LEARNING_RATE = 0.001
INPUT_PLANES = 40


@dataclass(frozen=True)
class Variant:
    name: str
    version: str
    small: bool = False
    weighted: bool = False

    @property
    def engine(self):
        return f"Davi_{self.version}_Bis"


VARIANTS = (
    Variant("regular", "8.1.0"),
    Variant("small", "8.1.1", small=True),
    Variant("elo", "8.1.2", weighted=True),
    Variant("small-elo", "8.1.3", small=True, weighted=True),
)


def event(run, kind, **fields):
    row = {"event": kind, **fields}
    with (run / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def build_model(variant):
    # Build shared and value layers in the same order for all four variants.
    torch.manual_seed(SEED)
    model = SantoriniZeroNet()
    model.shared_conv[0] = nn.Conv2d(INPUT_PLANES, 64, 3, padding=1)
    if variant.small:
        model.policy_head = nn.Sequential(
            nn.Conv2d(256, 32, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Flatten(),
            nn.Linear(32 * 25, 677),
        )
    trunk = getattr(variant, "trunk", ())
    if trunk:
        # Keyd trunk variants: plain 3x3 conv + batch norm + ReLU layers of these widths, the
        # heads' first 1x1 convolution reading the last width. Without one the network is unchanged.
        layers, width = [], INPUT_PLANES
        for out in trunk:
            layers += [nn.Conv2d(width, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU()]
            width = out
        model.shared_conv = nn.Sequential(*layers)
        model.policy_head[0] = nn.Conv2d(width, model.policy_head[0].out_channels, 1)
        model.value_head[0] = nn.Conv2d(width, model.value_head[0].out_channels, 1)
    return model


def tensorize(rows, device):
    # Same 40 planes as engine/src/evaluation.h. Transfer the packed rows once,
    # then build the planes without host synchronization.
    packed = np.empty((len(rows), 61), dtype=np.int16)
    packed[:, :54] = rows["position"]
    packed[:, 54] = rows["phase"]
    for index, key in enumerate(rows["turn_context"].dtype.names, start=55):
        packed[:, index] = rows["turn_context"][key]
    packed[:, 59] = rows["value"]
    packed[:, 60] = rows["policy"]
    raw = torch.from_numpy(packed).to(device=device, dtype=torch.long)
    x = torch.zeros((len(rows), INPUT_PLANES, 25), device=device)
    heights, occupants = raw[:, :50:2] - 48, raw[:, 1:50:2]
    gray = raw[:, 50] == ord("0")
    x[:, :4] = F.one_hot(heights, 5)[:, :, 1:].transpose(1, 2)
    x[:, 4] = occupants == torch.where(gray, ord("G"), ord("B"))[:, None]
    x[:, 5] = occupants == torch.where(gray, ord("B"), ord("G"))[:, None]
    x[:, 6] = gray[:, None]
    x[:, 7] = (raw[:, 53] == ord("1"))[:, None]
    mine = torch.where(gray, raw[:, 51], raw[:, 52])
    theirs = torch.where(gray, raw[:, 52], raw[:, 51])
    for offset, extra, code in ((8, 36, mine), (18, 38, theirs)):
        digit = code - ord("0")
        old = (digit >= 0) & (digit < 10)
        x[:, offset:offset + 10] = (F.one_hot(digit.clamp(0, 9), 10) * old[:, None])[:, :, None]
        x[:, extra] = (code == ord("A"))[:, None]
        x[:, extra + 1] = (code == ord("H"))[:, None]
    phase = raw[:, 54]
    pre_move = (phase == 2) & (mine == ord("9"))
    x[:, 28] = ((phase == 0) | (phase == 3))[:, None]
    x[:, 29] = (phase == 1)[:, None]
    x[:, 30] = ((phase == 2) & ~pre_move)[:, None]
    squares = raw[:, 55:58]
    x[:, 31:34].scatter_(2, squares.clamp_min(0).unsqueeze(2), (squares >= 0).float().unsqueeze(2))
    x[:, 34] = raw[:, 58:59]
    x[:, 35] = pre_move[:, None]
    return x.reshape(-1, INPUT_PLANES, 5, 5), raw[:, 59:60].float(), raw[:, 60].contiguous()


def train_batch(model, optimizer, x, value_target, policy_target, weights, soft=None):
    """soft: (row positions in the batch, (n, 677) target distributions) replacing those rows'
    one-hot policy target (Mirage visit targets); None leaves the loss exactly as before."""
    optimizer.zero_grad(set_to_none=True)
    policy, value = model(x)
    policy_ce = F.cross_entropy(policy, policy_target, reduction="none")
    if soft is not None:
        where, target = soft
        soft_ce = -(target * F.log_softmax(policy.index_select(0, where), 1)).sum(1)
        policy_ce = policy_ce.index_copy(0, where, soft_ce)
    value_loss = F.binary_cross_entropy_with_logits(value, value_target)
    policy_loss = (policy_ce * weights).mean() if weights is not None else policy_ce.mean()
    (value_loss + policy_loss).backward()
    optimizer.step()
    return value_loss.detach(), policy_loss.detach(), policy_ce.detach().mean()


from visit_targets import soft_tensor  # noqa: E402


def train_epoch(model, optimizer, variant, arrays, index, weights, epoch, budget, run, device, packed, labels=None):
    boundaries = np.cumsum([0, *(len(keep) for keep in index)])
    rng = np.random.default_rng(SEED + epoch)
    order = rng.permutation(len(weights))[:budget]
    # Draw one of the eight orientations without multiplying the epoch's work.
    orientations = (rng.integers(0, 8, size=len(weights), dtype=np.uint8) + epoch - 1) % 8
    d4 = orientations[order]
    torch.cuda.manual_seed(SEED + epoch)
    model.train()
    sums = torch.zeros(3, device=device)
    started = time.monotonic()
    completed = 0
    for batch, begin in enumerate(range(0, len(order), BATCH), 1):
        ids = order[begin:begin + BATCH]
        view = d4[begin:begin + BATCH]
        if packed is None:
            rows = np.empty(len(ids), dtype=arrays[0].dtype)
            for part, (source, keep) in enumerate(zip(arrays, index, strict=True)):
                start, stop = boundaries[part:part + 2]
                within = (ids >= start) & (ids < stop)
                rows[within] = source[8 * keep[ids[within] - start] + view[within]]
        else:
            rows = oriented(packed[ids], view)
        x, yv, yp = tensorize(rows, device)
        w = torch.from_numpy(weights[ids]).to(device) if variant.weighted else None
        soft = None
        if labels is not None:
            numbers = labels.label_of[ids]
            sel = np.flatnonzero(numbers >= 0)
            if len(sel):
                target = soft_tensor(labels.actions[numbers[sel]], labels.probs[numbers[sel]], view[sel], device)
                soft = torch.from_numpy(sel).to(device), target
                mix = getattr(variant, "value_mix", 0.0)
                if mix:
                    # Magnus: value target = (1 - mix) * game result + mix * search value (q mapped to [0, 1]).
                    q = torch.from_numpy((labels.q[numbers[sel]] + 1) / 2).to(device)
                    where = soft[0]
                    yv = yv.index_copy(0, where, (1 - mix) * yv.index_select(0, where) + mix * q[:, None])
        losses = train_batch(model, optimizer, x, yv, yp, w, soft)
        sums += torch.stack(losses) * len(ids)
        completed += len(ids)
        if batch == 1 or batch % 1000 == 0 or completed == len(order):
            losses_now = (sums / completed).tolist()
            if not np.isfinite(losses_now).all():
                raise FloatingPointError(f"Nonfinite loss in {variant.name}")
            event(run, "progress", variant=variant.name, epoch=epoch, rows=completed,
                  total_rows=len(order), value_loss=losses_now[0], policy_loss=losses_now[1],
                  rows_per_second=round(completed / max(time.monotonic() - started, 0.001)))
            if (run / "STOP").exists():
                raise InterruptedError("STOP file")
    return dict(zip(("train_value_loss", "train_policy_loss", "train_unweighted_policy_ce"),
                    (sums / completed).tolist(), strict=True))


@torch.inference_mode()
def evaluate(model, rows, device):
    model.eval()
    totals = torch.zeros((2, 5), dtype=torch.float64, device=device)
    for begin in range(0, len(rows), 1024):
        block = rows[begin:begin + 1024]
        x, yv, yp = tensorize(block, device)
        policy, value = model(x)
        per_row = torch.stack((
            F.binary_cross_entropy_with_logits(value, yv, reduction="none")[:, 0],
            F.cross_entropy(policy, yp, reduction="none"),
            (value[:, 0] > 0) == (yv[:, 0] > 0.5),
            policy.argmax(1) == yp,
            torch.ones_like(yp),
        ))
        new_god = np.isin(block["position"][:, 51:53], [ord("A"), ord("H")]).any(axis=1)
        new_god = torch.from_numpy(new_god).to(device=device)
        totals[0] += per_row.sum(dim=1, dtype=torch.float64)
        totals[1] += (per_row * new_god).sum(dim=1, dtype=torch.float64)
    results = {}
    for name, (vl, pl, va, pa, n) in zip(("all", "new_gods"), totals.tolist(), strict=True):
        if n:
            results[name] = {"rows": int(n), "value_loss": vl / n, "policy_ce": pl / n,
                             "value_accuracy": va / n, "policy_accuracy": pa / n,
                             "combined_loss": (vl + pl) / n}
    return results


def checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def export(run, variant, best, validation, device):
    model = build_model(variant).eval()
    model.load_state_dict(best["weights"])
    x, _, _ = tensorize(validation[:64], "cpu")
    variant_dir = run / variant.name
    model_path = variant_dir / "santorini_evaluator.pt"
    temp = model_path.with_suffix(".tmp")
    with torch.inference_mode():
        torch.jit.trace(model, x[:1]).save(str(temp))
        restored = torch.jit.load(str(temp), map_location="cpu").eval()
        for expected, actual in zip(model(x), restored(x), strict=True):
            torch.testing.assert_close(expected, actual)
        for expected, actual in zip(model.to(device)(x.to(device)), restored.to(device)(x.to(device)), strict=True):
            torch.testing.assert_close(expected, actual)
    temp.replace(model_path)
    return {"engine": variant.engine, "variant": variant.name,
            "policy_parameters": sum(p.numel() for p in model.policy_head.parameters()),
            "best_epoch": best["epoch"], "validation": best["validation"],
            "torchscript_sha256": sha256(model_path), "torchscript_reload_rows": len(x)}


def run_training(args, data_dir, run, manifest):
    train, val, _ = load_rows(args.old_glub, args.scratch, data_dir / "replays")
    with np.load(checked(data_dir / "split.npz", manifest["split_sha256"])) as split:
        index = tuple(split[f"segment_{i}"] for i in range(len(train)))
        weights = split["weights"]
    packed, packed_meta = None, None
    if args.packed_rows:
        packed_meta = read_json(data_dir / "compact-rows.json")
        if packed_meta["split_sha256"] != manifest["split_sha256"]:
            raise ValueError("Compact rows were prepared from a different training split")
        packed = np.load(checked(data_dir / "compact-rows.npy", packed_meta["sha256"]))
        if packed.dtype != COMPACT or len(packed) != len(weights):
            raise ValueError("Unexpected compact training array layout")
    validation = np.concatenate(val)
    if args.validation_rows:
        keep = np.random.default_rng(SEED).choice(len(validation), args.validation_rows, replace=False)
        validation = validation[np.sort(keep)]
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    budget = min(args.rows or len(weights), len(weights))
    recipe = {
        "source_commit": args.commit, "data_manifest_sha256": sha256(data_dir / "data-manifest.json"),
        "epochs": args.epochs, "train_rows_per_epoch": budget, "validation_rows": len(validation),
        "sampler": "same seeded shuffled rows and one D4 orientation per row per epoch",
        "seed": SEED, "batch": BATCH, "optimizer": "Adam", "lr": LEARNING_RATE,
        "precision": "float32 with TF32 enabled", "torch": torch.__version__,
        "checkpoint_selection": "lowest unweighted validation policy cross-entropy plus value BCE",
        "variants": [vars(v) for v in VARIANTS],
    }
    recipe_path = run / "run-manifest.json"
    if recipe_path.exists():
        existing = read_json(recipe_path)
        if args.continue_source and packed_meta:
            expected = recipe | {"source_commit": args.continue_source}
            if existing != expected:
                raise ValueError("The continuation must preserve the original experiment recipe")
            write_json(run / "packed-continuation.json", {
                "original_source_commit": args.continue_source, "continuation_source_commit": args.commit,
                "compact_data": packed_meta,
            })
            recipe = existing
        elif existing != recipe:
            raise ValueError("Run directory already uses a different experiment recipe")
    else:
        write_json(recipe_path, recipe)
    states = {}
    random.seed(SEED)
    for variant in VARIANTS:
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
    for epoch in range(1, args.epochs + 1):
        for variant in VARIANTS:
            model, optimizer, last, state = states[variant]
            if state["completed"] >= epoch:
                continue
            started = time.monotonic()
            losses = train_epoch(model, optimizer, variant, train, index, weights, epoch, budget, run, device, packed)
            metrics = evaluate(model, validation, device)
            record = {"epoch": epoch, "validation": metrics, **losses, "seconds": time.monotonic() - started}
            if not state["best"] or metrics["all"]["combined_loss"] < state["best"]["validation"]["all"]["combined_loss"]:
                state["best"] = record | {"weights": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
            state["completed"] = epoch
            state["metrics"].append(record)
            checkpoint(last, state | {"model": model.state_dict(), "optimizer": optimizer.state_dict()})
            write_json(last.parent / "metrics.json", state["metrics"])
            event(run, "epoch_complete", variant=variant.name, **record)
    results = [export(run, variant, states[variant][3]["best"], validation, device) for variant in VARIANTS]
    write_json(run / "results.json", results)
    event(run, "training_complete", output=str(run / "results.json"), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--old-glub", type=Path, default=REPO.parent / "santorini-davi-glub-61")
    parser.add_argument("--scratch", type=Path, default=REPO.parent / "santorini-davi-explore")
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--validation-rows", type=int)
    parser.add_argument("--run-name", default="training")
    parser.add_argument("--packed-rows", action="store_true")
    parser.add_argument("--continue-source")
    args = parser.parse_args()
    if any(value is not None and value <= 0 for value in (args.epochs, args.rows, args.validation_rows)):
        parser.error("The budget and epoch count must be positive")
    args.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare" and args.ratings is None:
        parser.error("prepare requires --ratings")
    run = directory if args.action == "prepare" else directory / args.run_name
    run.mkdir(exist_ok=True)
    lock = run / "running.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if args.action == "prepare":
            manifest = prepare(args.old_glub, args.scratch, directory / "replays", MEDIATOR,
                               args.ratings.resolve(), directory, args.commit)
            event(run, "data_prepared", **manifest)
        else:
            manifest = read_json(directory / "data-manifest.json")
            run_training(args, directory, run, manifest)
    except InterruptedError:
        event(run, "stopped")
    finally:
        lock.unlink()
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
