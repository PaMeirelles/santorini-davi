"""Compact the exact eligible training rows and reconstruct their saved D4 views."""
import argparse
from pathlib import Path

import numpy as np

from bis_replays import BOARD_SOURCES, POLICY_TARGETS, SQUARE_TARGETS
from paths import REPO
from policy_ablation_data import ROW, checked, load_rows, read_json, sha256, write_json


FIELDS = ("position", "phase", "policy", "value", "turn_context")
COMPACT = np.dtype([(name, ROW.fields[name][0]) for name in FIELDS])


def oriented(rows, transforms):
    cells = rows["position"][:, :50].reshape(-1, 25, 2)
    cells[:] = np.take_along_axis(cells, BOARD_SOURCES[transforms, :, None], axis=1)
    for name in rows["turn_context"].dtype.names[:3]:
        square = rows["turn_context"][name]
        square[:] = SQUARE_TARGETS[transforms, square]
    rows["policy"] = POLICY_TARGETS[transforms, rows["policy"]]
    return rows


def pack(directory, old_glub, scratch):
    manifest = read_json(directory / "data-manifest.json")
    train, _, _ = load_rows(old_glub, scratch, directory / "replays")
    with np.load(checked(directory / "split.npz", manifest["split_sha256"])) as split:
        keeps = [split[f"segment_{i}"] for i in range(len(train))]
    target = directory / "compact-rows.npy"
    temporary = target.with_name("compact-rows.tmp.npy")
    compact = np.lib.format.open_memmap(temporary, mode="w+", dtype=COMPACT,
                                       shape=(sum(map(len, keeps)),))
    offset = 0
    rng = np.random.default_rng(42)
    verified = 0
    for array, keep in zip(train, keeps, strict=True):
        for begin in range(0, len(keep), 100_000):
            groups = keep[begin:begin + 100_000]
            source = array[groups * 8]
            block = compact[offset + begin:offset + begin + len(source)]
            for name in FIELDS:
                block[name] = source[name]
        sample = rng.choice(len(keep), min(len(keep), 2048), replace=False)
        for symmetry in range(8):
            rebuilt = oriented(compact[offset + sample], np.full(len(sample), symmetry))
            archived = array[8 * keep[sample] + symmetry]
            for name in FIELDS:
                np.testing.assert_array_equal(rebuilt[name], archived[name])
            verified += len(sample)
        offset += len(keep)
        print(f"Packed {offset:,} of {len(compact):,} training rows", flush=True)
    compact.flush()
    del block, compact
    temporary.replace(target)
    write_json(directory / "compact-rows.json", {
        "split_sha256": manifest["split_sha256"], "sha256": sha256(target),
        "rows": offset, "orientation_checks": verified,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--old-glub", type=Path, default=REPO.parent / "santorini-davi-glub-61")
    parser.add_argument("--scratch", type=Path, default=REPO.parent / "santorini-davi-explore")
    args = parser.parse_args()
    pack(args.directory.resolve(), args.old_glub, args.scratch)
