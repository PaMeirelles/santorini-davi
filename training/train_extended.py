"""Train Davi 13.0.2 Magnus's recipe on the frozen corpus plus later replay segments.

Corpus: segments 0-2 are the frozen Bis/Knight/Lord/Magnus corpus (Lord labels); every later
segment is an output of prepare_current_replays.py labelled by tuning/mirage_record.py. Rows that
share a D4 position class with any validation row, old or new, are left out of training, and so
are rows without a label (the actions a replay records after its winning move).

Recipe, unchanged from 13.0.2 (variant magnus100, last epoch): network, Adam, batch, seed, one D4
orientation per row and epoch, policy target = 3200-visit distribution, value target = root q.

Validation is reported on two sets: "frozen", the held-out games every earlier network was
measured on, and "added", those of the later segments. Both are scored against game results and
played moves; --baseline scores an existing checkpoint on them for comparison.

Usage: python train_extended.py prepare DATA --segments DIR [DIR ...] --visits RUN[,RUN...]
       python train_extended.py train DATA RUN [--epochs 24] [--baseline last.pth]
       python train_extended.py report RUN
"""
import argparse
from contextlib import closing
import ctypes
from multiprocessing import Pool
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import psutil
import torch

from compact_policy_rows import COMPACT, FIELDS, oriented
from keyd_weights import FROZEN, OLD_GLUB, SCRATCH
from paths import REPO
from policy_ablation_data import ROW, checked, exclude_validation, load_rows, read_json, sha256, write_json
from train_keyd import BY_NAME
from train_policy_ablation import (BATCH, LEARNING_RATE, SEED, build_model, checkpoint, evaluate, event, export,
                                   train_epoch)
from visit_targets import VisitLabels, connect, load_labels

RECIPE = BY_NAME["magnus100"]
LABEL_FILES = ("actions", "probs", "q")


def segment_rows(directories):
    """(train arrays, frozen validation, added validation, manifests) of all segments."""
    train, frozen_val, _ = load_rows(OLD_GLUB, SCRATCH, FROZEN / "replays")
    train, added, manifests = list(train), [], []
    for directory in directories:
        manifest = read_json(directory / "manifest.json")
        rows = np.load(directory / "train.npy", mmap_mode="r")
        val = np.load(directory / "validation.npy", mmap_mode="r")
        if (rows.dtype != ROW or val.dtype != ROW or len(rows) != manifest["train_views"] or len(rows) % 8
                or len(val) != manifest["validation_rows"]):
            raise ValueError(f"Unexpected replay layout in {directory}")
        train.append(rows)
        added.append(val)
        manifests.append(manifest)
    return train, frozen_val, added, manifests


def labelled(runs, segment, count):
    """Which decisions of the segment have a label."""
    has = np.zeros(count, dtype=bool)
    with closing(connect()) as conn, conn.cursor(name="labelled") as cur:
        cur.itersize = 200_000
        cur.execute("""SELECT corpus_decision FROM tb_visit_decisions JOIN tb_visit_runs USING (run_id)
                       WHERE name = ANY(%s) AND corpus_segment = %s AND corpus_decision IS NOT NULL""",
                    (runs, segment))
        for (decision,) in cur:
            has[decision] = True
    return has


def load_run(job):
    """One run's labels, saved next to the corpus (a separate process per run)."""
    directory, name = job
    with np.load(directory / "split.npz") as split:
        keeps = [split[f"segment_{i}"] for i in range(len(split.files))]
    found = load_labels(name, keeps)
    for field in ("rows", *LABEL_FILES):
        np.save(directory / f"part-{name}-{field}.npy", getattr(found, field))
    return name, len(found.rows)


def prepare(args):
    out = args.data.resolve()
    if (out / "data-manifest.json").exists():
        raise ValueError("Use a new data directory")
    out.mkdir(parents=True, exist_ok=True)
    directories = [p.resolve() for p in args.segments]
    train, frozen_val, added, manifests = segment_rows(directories)
    frozen = read_json(FROZEN / "data-manifest.json")
    with np.load(checked(FROZEN / "split.npz", frozen["split_sha256"])) as split:
        keeps = [split[f"segment_{i}"] for i in range(3)]
    new_runs = [r.strip() for r in args.visits.split(",") if r.strip()]
    keys = np.unique(np.concatenate([rows["key"] for rows in (*frozen_val, *added)]))
    counts = []
    for segment, rows in enumerate(train):
        before = len(keeps[segment]) if segment < 3 else len(rows) // 8
        clean = exclude_validation(rows[::8], keys)
        if segment < 3:
            keep = keeps[segment][np.isin(keeps[segment], clean)]
            unlabelled = 0
        else:
            has = labelled(new_runs, segment, len(rows) // 8)
            keep = clean[has[clean]]
            unlabelled = len(clean) - len(keep)
            keeps.append(keep)
        keeps[segment] = keep
        counts.append({"segment": segment, "before": before, "kept": len(keep), "unlabelled": unlabelled,
                       "shared_with_validation": before - len(keep) - unlabelled})
        print(counts[-1], flush=True)
    np.savez(out / "split.npz", **{f"segment_{i}": keep for i, keep in enumerate(keeps)})

    total = sum(map(len, keeps))
    compact = np.lib.format.open_memmap(out / "compact-rows.npy", mode="w+", dtype=COMPACT, shape=(total,))
    offset, rng = 0, np.random.default_rng(42)
    for rows, keep in zip(train, keeps, strict=True):
        for begin in range(0, len(keep), 100_000):
            source = rows[keep[begin:begin + 100_000] * 8]
            for name in FIELDS:
                compact[name][offset + begin:offset + begin + len(source)] = source[name]
        sample = rng.choice(len(keep), min(len(keep), 2048), replace=False)
        for symmetry in range(8):
            rebuilt = oriented(compact[offset + sample], np.full(len(sample), symmetry))
            for name in FIELDS:
                np.testing.assert_array_equal(rebuilt[name], rows[8 * keep[sample] + symmetry][name])
        offset += len(keep)
        print(f"Packed {offset:,} of {total:,} training rows", flush=True)
    compact.flush()
    del compact

    runs = [r.strip() for r in RECIPE.visits.split(",")] + new_runs
    with Pool(args.workers) as pool:
        for name, n in pool.imap_unordered(load_run, [(out, name) for name in runs]):
            print(f"Loaded {n:,} labels of {name}", flush=True)
    parts = {name: np.load(out / f"part-{name}-rows.npy") for name in runs}
    filled = np.zeros(total, dtype=np.uint8)
    for rows in parts.values():
        np.add.at(filled, rows, 1)
    if not (filled == 1).all():
        raise ValueError(f"{int((filled == 0).sum())} training rows without a label, {int((filled > 1).sum())} with several")
    files = {}
    for field in LABEL_FILES:
        first = np.load(out / f"part-{runs[0]}-{field}.npy", mmap_mode="r")
        merged = np.lib.format.open_memmap(out / f"labels-{field}.npy", mode="w+", dtype=first.dtype,
                                           shape=(total, *first.shape[1:]))
        for name in runs:
            part = np.load(out / f"part-{name}-{field}.npy", mmap_mode="r")
            order = np.argsort(parts[name])
            for begin in range(0, len(order), 500_000):
                at = order[begin:begin + 500_000]
                merged[parts[name][at]] = part[at]
            del part
        merged.flush()
        del merged, first
    for name in runs:
        for field in ("rows", *LABEL_FILES):
            (out / f"part-{name}-{field}.npy").unlink()
    for name in ("split.npz", "compact-rows.npy", *(f"labels-{field}.npy" for field in LABEL_FILES)):
        files[name] = sha256(out / name)
    write_json(out / "data-manifest.json", {
        "rows": total, "segments": counts, "visit_runs": runs, "files": files,
        "segment_directories": [str(d) for d in directories],
        "segment_manifests_sha256": [sha256(d / "manifest.json") for d in directories],
        "validation_rows": {"frozen": sum(map(len, frozen_val)), "added": sum(map(len, added))},
        "source_commit": args.commit})
    print(f"Prepared {total:,} training rows", flush=True)


def scores(model, sets, device):
    return {name: evaluate(model, rows, device) for name, rows in sets.items()}


def line(validation):
    return "; ".join(f"{name} policy CE {v['all']['policy_ce']:.4f}, value loss {v['all']['value_loss']:.4f}, "
                     f"value accuracy {v['all']['value_accuracy']:.4f}" for name, v in validation.items())


def train(args):
    data, run = args.data.resolve(), args.run
    manifest = read_json(data / "data-manifest.json")
    total = manifest["rows"]
    _, frozen_val, added, _ = segment_rows([Path(d) for d in manifest["segment_directories"]])
    sets = {"frozen": np.concatenate(frozen_val), "added": np.concatenate(added)}
    if args.validation_rows:
        rng = np.random.default_rng(SEED)
        sets = {k: v[np.sort(rng.choice(len(v), min(len(v), args.validation_rows), replace=False))]
                for k, v in sets.items()}
    packed = np.load(checked(data / "compact-rows.npy", manifest["files"]["compact-rows.npy"]))
    actions, probs, q = (np.load(checked(data / f"labels-{f}.npy", manifest["files"][f"labels-{f}.npy"]))
                         for f in LABEL_FILES)
    if packed.dtype != COMPACT or not len(packed) == len(actions) == len(probs) == len(q) == total:
        raise ValueError("Unexpected compact training array layout")
    labels = VisitLabels(np.arange(total), actions, probs, None, None, q)
    labels.label_of = labels.rows  # every training row has a label, stored in row order
    with np.load(data / "split.npz") as split:
        index = tuple(split[f"segment_{i}"] for i in range(len(split.files)))
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    budget = min(args.rows or total, total)
    recipe = {
        "source_commit": args.commit, "data": str(data), "data_manifest_sha256": sha256(data / "data-manifest.json"),
        "recipe_of": f"{RECIPE.name} (Davi 13.0.2 Magnus)", "value_mix": RECIPE.value_mix, "trunk": list(RECIPE.trunk),
        "epochs": args.epochs, "train_rows_per_epoch": budget, "validation_rows": {k: len(v) for k, v in sets.items()},
        "seed": SEED, "batch": BATCH, "optimizer": "Adam", "lr": LEARNING_RATE, "torch": torch.__version__,
        "checkpoint_selection": "last epoch, as 13.0.2"}
    recipe_path = run / "run-manifest.json"
    if not recipe_path.exists():
        write_json(recipe_path, recipe)
    elif read_json(recipe_path) != recipe:
        raise ValueError("Run directory already uses a different experiment recipe")
    random.seed(SEED)
    model = build_model(RECIPE).to(device, memory_format=torch.channels_last)
    if args.baseline and not (run / "baseline.json").exists():
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(torch.load(args.baseline, map_location=device, weights_only=True)["model"])
        base = scores(model, sets, device)
        write_json(run / "baseline.json", {"checkpoint": str(args.baseline), "validation": base})
        print(f"Baseline {args.baseline}: {line(base)}", flush=True)
        model.load_state_dict(initial)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=True)
    (run / RECIPE.name).mkdir(exist_ok=True)
    last = run / RECIPE.name / "last.pth"
    state = {"completed": 0, "metrics": []}
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(saved.pop("model"))
        optimizer.load_state_dict(saved.pop("optimizer"))
        state = saved
    event(run, "training_started", **recipe)
    ones = np.ones(total, dtype=np.float32)
    for epoch in range(state["completed"] + 1, args.epochs + 1):
        started = time.monotonic()
        losses = train_epoch(model, optimizer, RECIPE, (packed,), index, ones, epoch, budget, run, device, packed, labels)
        record = {"epoch": epoch, "validation": scores(model, sets, device), **losses,
                  "seconds": time.monotonic() - started}
        state["completed"] = epoch
        state["metrics"].append(record)
        checkpoint(last, state | {"model": model.state_dict(), "optimizer": optimizer.state_dict()})
        write_json(run / "metrics.json", state["metrics"])
        event(run, "epoch_complete", **record)
        print(f"PROGRESS {epoch}/{args.epochs} epoch: {line(record['validation'])} ({record['seconds']:.0f} s)", flush=True)
    final = state["metrics"][-1] | {"weights": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    result = export(run, RECIPE, final, sets["frozen"], device)
    result.pop("engine")  # the package gets its own name and version
    result["epoch"] = result.pop("best_epoch")
    write_json(run / "results.json", result)
    event(run, "training_complete", output=str(run / "results.json"))
    print("NOTIFY Training on the extended corpus is done\n" + report(run), flush=True)


def report(run):
    lines = []
    if (run / "baseline.json").exists():
        lines.append("Magnus 13.0.2: " + line(read_json(run / "baseline.json")["validation"]))
    if (run / "metrics.json").exists():
        metrics = read_json(run / "metrics.json")
        lines += [f"epoch {m['epoch']}: {line(m['validation'])}" for m in metrics[-3:]]
    return "\n".join(lines) or "no epoch finished yet"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("data", type=Path)
    p.add_argument("--segments", type=Path, nargs="+", required=True, help="snapshot of segment 3, then 4, ...")
    p.add_argument("--visits", required=True, help="tb_visit_runs names labelling those segments, comma-separated")
    p.add_argument("--workers", type=int, default=3)
    t = sub.add_parser("train")
    t.add_argument("data", type=Path)
    t.add_argument("run", type=Path)
    t.add_argument("--epochs", type=int, default=24)
    t.add_argument("--rows", type=int)
    t.add_argument("--validation-rows", type=int)
    t.add_argument("--baseline", type=Path)
    r = sub.add_parser("report")
    r.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        print(report(args.run))
        return
    args.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "training"], cwd=REPO, text=True).strip():
        parser.error("Commit the training code first: the run records the source commit")
    if args.action == "prepare":
        prepare(args)
        return
    args.run = args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    lock = args.run / "running.lock"
    if lock.exists() and not psutil.pid_exists(int(lock.read_text())):
        lock.unlink()  # left by a reboot
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        train(args)
    except InterruptedError:
        event(args.run, "stopped")
    finally:
        lock.unlink()
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
