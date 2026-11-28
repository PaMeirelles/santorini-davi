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


def train(source, corpus, dataset, run_dir):
    os.environ["DAVI_CORPUS"] = str(corpus)
    os.environ["DAVI_SAGE_RUN"] = str(run_dir)
    import train_joker as training

    with (run_dir / "running.lock").open("x", encoding="utf-8") as lock:
        lock.write(str(os.getpid()))
    try:
        manifest = {
            "version": VERSION,
            "source_commit": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "dataset_manifest_sha256": sha256(source / "dataset.json"),
            "training_views_per_row": ORIENTATIONS,
            "validation_views_per_row": 1,
            "games": dataset["games"],
            "train_examples_per_epoch": ORIENTATIONS * dataset["split"]["train_samples"],
            "validation_samples": dataset["split"]["validation_samples"],
        }
        manifest_path = run_dir / "run-manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Existing Glub run uses a different recipe or source")
        else:
            training.save_json(manifest_path.name, manifest)
        data, train_indices, validation = training.split_data(
            corpus / "samples.bin", dataset, context_path=source / "context.bin")
        train_views = (train_indices.astype(np.int32)[:, None] * ORIENTATIONS
                       + np.arange(ORIENTATIONS, dtype=np.int32)).ravel()
        training.train(corpus / "samples.bin", dataset, artifact_name=ARTIFACT,
                       data_split=(SymmetryRows(data), train_views, validation * ORIENTATIONS))
    finally:
        (run_dir / "running.lock").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train"))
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
        train(source, corpus, dataset, run_dir)


if __name__ == "__main__":
    main()
