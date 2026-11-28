"""Train Glub on all eight orientations of Route's frozen training rows."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from board_symmetry import TRANSFORMS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT.with_name("santorini-davi-sage") / "data" / "sage-run"
VERSION = "Davi 6.0.0 Glub"
ARTIFACT = "glub-6.0.0"
BOARD_SOURCES = np.asarray(TRANSFORMS)
ORIENTATIONS = len(BOARD_SOURCES)
DESTINATIONS = np.argsort(BOARD_SOURCES, axis=1)
SQUARE_TARGETS = np.column_stack((DESTINATIONS, np.full(ORIENTATIONS, -1)))
MOVES = (25 * DESTINATIONS[:, :, None] + DESTINATIONS[:, None, :]).reshape(ORIENTATIONS, 625)
POLICY_TARGETS = np.column_stack((MOVES, 625 + DESTINATIONS, 650 + DESTINATIONS,
                                  np.tile([675, 676], (ORIENTATIONS, 1))))


class SymmetryRows:
    """Read a physical row and transform the board, context and policy together."""

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, indices):
        source, transforms = np.divmod(indices, ORIENTATIONS)
        rows = self.rows[source]
        positions = rows["position"][:, :50].reshape(-1, 25, 2)
        positions[:] = np.take_along_axis(positions, BOARD_SOURCES[transforms, :, None], axis=1)
        context = rows["turn_context"]
        for field in ("active_worker", "movement_origin", "previous_build"):
            context[field] = SQUARE_TARGETS[transforms, context[field]]
        rows["policy"] = POLICY_TARGETS[transforms, rows["policy"]]
        return rows


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_source(source):
    dataset = json.loads((source / "dataset.json").read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "docs/provenance/joker-context-dataset.json").read_text(encoding="utf-8"))
    for field in ("source_sha256", "context_sha256", "games", "samples", "split"):
        if dataset[field] != frozen[field]:
            raise ValueError(f"Expected Route's original frozen corpus: {field} differs")
    if dataset["input_planes"] != 36:
        raise ValueError("Expected the 36-plane context used by Route")
    corpus = Path(dataset["source_dataset"]).resolve(strict=True)
    inputs = {corpus / name: digest for name, digest in frozen["source_sha256"].items()}
    inputs[source / "context.bin"] = frozen["context_sha256"]
    for path, expected in inputs.items():
        if sha256(path) != expected:
            raise ValueError(f"Frozen Route input changed: {path}")
    audit = json.loads((corpus / "split-audit.json").read_text(encoding="utf-8"))
    if audit["remaining_full_d4_overlap"] != 0:
        raise ValueError("Route training and validation overlap under D4")
    return corpus, dataset


def load_training(corpus, run_dir):
    os.environ["DAVI_CORPUS"] = str(corpus)
    os.environ["DAVI_SAGE_RUN"] = str(run_dir)
    import train_joker as training

    return training


def dataset_recipe(source, dataset):
    return {
        "version": VERSION,
        "dataset_manifest_sha256": sha256(source / "dataset.json"),
        "training_views_per_row": ORIENTATIONS,
        "validation_views_per_row": 1,
        "games": dataset["games"],
        "train_examples_per_epoch": ORIENTATIONS * dataset["split"]["train_samples"],
        "validation_samples": dataset["split"]["validation_samples"],
    }


def open_prepared(run_dir, recipe):
    manifest = json.loads((run_dir / "prepared-data.json").read_text(encoding="utf-8"))
    path = run_dir / "glub-rows.npy"
    if manifest["recipe"] != recipe or sha256(path) != manifest["rows_sha256"]:
        raise ValueError("Prepared Glub rows or frozen source have changed")
    rows = np.load(path, mmap_mode="r")
    if len(rows) != recipe["train_examples_per_epoch"] + recipe["validation_samples"]:
        raise ValueError("Unexpected prepared Glub row count")
    return rows, manifest


def prepare(source, corpus, dataset, run_dir, training):
    recipe = dataset_recipe(source, dataset)
    manifest_path = run_dir / "prepared-data.json"
    if manifest_path.exists():
        _, manifest = open_prepared(run_dir, recipe)
        print(json.dumps(manifest, indent=2), flush=True)
        return
    data, train_indices, validation = training.split_data(
        corpus / "samples.bin", dataset, context_path=source / "context.bin")
    views = SymmetryRows(data)
    train_count = recipe["train_examples_per_epoch"]
    temporary = run_dir / "glub-rows.tmp.npy"
    prepared = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=data.dtype, shape=(train_count + len(validation),))
    transforms = np.arange(ORIENTATIONS)
    chunk_size = 8192
    try:
        for start in range(0, len(train_indices), chunk_size):
            indices = train_indices[start:start + chunk_size]
            row_ids = (indices[:, None] * ORIENTATIONS + transforms).ravel()
            begin = start * ORIENTATIONS
            prepared[begin:begin + len(row_ids)] = views[row_ids]
        for start in range(0, len(validation), chunk_size):
            indices = validation[start:start + chunk_size]
            begin = train_count + start
            prepared[begin:begin + len(indices)] = data[indices]
        prepared.flush()
    finally:
        del prepared
    manifest = {
        "recipe": recipe,
        "preparation_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "rows_sha256": sha256(temporary),
    }
    temporary.replace(run_dir / "glub-rows.npy")
    training.save_json(manifest_path.name, manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def run(action, source, corpus, dataset, run_dir):
    training = load_training(corpus, run_dir)
    with (run_dir / "running.lock").open("x", encoding="utf-8") as lock:
        lock.write(str(os.getpid()))
    try:
        if action == "prepare":
            prepare(source, corpus, dataset, run_dir, training)
            return
        recipe = dataset_recipe(source, dataset)
        data, prepared = open_prepared(run_dir, recipe)
        manifest = {
            **recipe,
            "source_commit": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "prepared_rows_sha256": prepared["rows_sha256"],
        }
        manifest_path = run_dir / "run-manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Existing Glub run uses a different recipe or source")
        else:
            training.save_json(manifest_path.name, manifest)
        train_count = recipe["train_examples_per_epoch"]
        train_indices = np.arange(train_count, dtype=np.int32)
        validation = np.arange(train_count, len(data), dtype=np.int32)
        training.train(corpus / "samples.bin", dataset, artifact_name=ARTIFACT,
                       data_split=(data, train_indices, validation))
    finally:
        (run_dir / "running.lock").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "prepare", "train"))
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "data" / "glub-run")
    args = parser.parse_args()
    source = args.source_run.resolve(strict=True)
    corpus, dataset = verify_source(source)
    if args.action == "check":
        print(f"Verified {dataset['games']:,} frozen Route games, "
              f"{dataset['split']['train_samples'] * ORIENTATIONS:,} training views per epoch, "
              f"and {dataset['split']['validation_samples']:,} unchanged validation rows.")
    else:
        run_dir = args.run_dir.resolve()
        if run_dir in (source, corpus):
            parser.error("Glub requires its own output directory")
        run(args.action, source, corpus, dataset, run_dir)


if __name__ == "__main__":
    main()
