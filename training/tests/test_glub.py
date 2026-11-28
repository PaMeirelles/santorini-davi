import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from board_symmetry import canonical_key, transform_position
from context import CONTEXT_RECORD, RECORD, Context, transform_context
from train_glub import ORIENTATIONS, SymmetryRows


class GlubSymmetryTest(unittest.TestCase):
    def test_board_context_and_actions_share_the_same_transform(self):
        position = "1G0N2B" + "0N" * 22 + "0191"
        context = Context(2, 4, -1, True)
        actions = [2 * 25 + 4, 625 + 7, 650 + 6, 675, 676, 4 * 25 + 4]
        dtype = np.dtype(RECORD.descr + [("turn_context", CONTEXT_RECORD)])
        base = np.zeros(len(actions), dtype=dtype)
        base["position"] = np.frombuffer(position.encode("ascii"), dtype=np.uint8)
        base["key"] = canonical_key(position).encode("ascii")
        base["turn_context"] = context.record()
        base["policy"] = actions
        base["phase"] = [0, 1, 2, 2, 2, 0]
        base["value"] = 1
        original = base.copy()
        rows = SymmetryRows(base)[np.arange(len(base) * ORIENTATIONS)]

        for transform in range(ORIENTATIONS):
            views = rows[transform::ORIENTATIONS]
            expected_position = transform_position(position, transform)
            expected_context = transform_context(context, transform)
            self.assertEqual(views[0]["position"].tobytes().decode(), expected_position)
            self.assertEqual(canonical_key(expected_position), canonical_key(position))
            self.assertEqual(views[0]["turn_context"].item(), expected_context.record())
            # Transform build squares using the context helper independently.
            build7 = transform_context(Context(previous_build=7), transform).previous_build
            build6 = transform_context(Context(previous_build=6), transform).previous_build
            start, end = expected_context.active_worker, expected_context.movement_origin
            np.testing.assert_array_equal(views["policy"], [
                25 * start + end, 625 + build7, 650 + build6, 675, 676, 26 * end,
            ])
            for field in ("key", "game", "phase", "value"):
                np.testing.assert_array_equal(views[field], base[field])
        np.testing.assert_array_equal(base, original)
