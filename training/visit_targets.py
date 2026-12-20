"""Visit-distribution policy targets (Mirage) for rows of the frozen Bis/Knight/Lord corpus.

Labels come from tb_visit_decisions (tuning/mirage_record.py for the fresh replays,
mirage_record_rows.py for any segment) and are joined to training rows by (corpus_segment,
corpus_decision): split.npz's keep array of a segment maps its training rows to its decisions. Target: normalized root visit counts, or one-hot on the
search's choice for win-check answers, proven wins and searches without visits.
"""
from contextlib import closing
import hashlib
import sys

import numpy as np
import torch

from bis_replays import POLICY_TARGETS
from paths import REPO

sys.path.insert(0, str(REPO / "tuning"))
from visit_store import connect  # noqa: E402

ACTIONS = 677
K = 48  # max children per decision (44 seen)


class VisitLabels:
    def __init__(self, rows, actions, probs, best, matches, q=None):
        self.rows, self.actions, self.probs, self.best, self.matches = rows, actions, probs, best, matches
        self.q = q  # root value of the search in [-1, 1], side to move (Magnus value targets)
        self.label_of = None

    def index(self, total_rows):
        """label_of[row] = label number or -1."""
        self.label_of = np.full(total_rows, -1, dtype=np.int64)
        self.label_of[self.rows] = np.arange(len(self.rows))
        return self

    def sha256(self):
        digest = hashlib.sha256()
        for array in (self.rows, self.actions, self.probs):
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()


def load_labels(runs, keeps):
    """Labels of the runs' decisions that are training rows (global row ids).

    runs: tb_visit_runs names, comma-separated. keeps: split.npz's keep arrays, one per segment, in
    row order; a decision is (corpus_segment, corpus_decision), and segment s's training rows start
    after those of the segments before it."""
    names = [r.strip() for r in runs.split(",") if r.strip()]
    starts = np.cumsum([0] + [len(keep) for keep in keeps])
    sorted_keeps = []
    for keep in keeps:
        order = np.argsort(keep)
        sorted_keeps.append((order, keep[order]))
    seen = np.zeros(starts[-1], dtype=bool)
    n = 0
    with closing(connect()) as conn, conn:
        conn.set_session(isolation_level="REPEATABLE READ", readonly=True)
        with conn.cursor() as cur:
            cur.execute("""SELECT count(*) FROM tb_visit_decisions JOIN tb_visit_runs USING (run_id)
                           WHERE name = ANY(%s) AND corpus_decision IS NOT NULL""", (names,))
            capacity = min(cur.fetchone()[0], starts[-1])
        rows = np.empty(capacity, dtype=np.int64)
        actions = np.empty((capacity, K), dtype=np.int16)
        probs = np.empty((capacity, K), dtype=np.float32)
        matches = np.empty(capacity, dtype=np.int64)
        best = np.empty(capacity, dtype=np.int64)
        root_q = np.empty(capacity, dtype=np.float32)
        with conn.cursor(name="visit_labels") as cur:
            cur.itersize = 50000
            cur.execute("""SELECT corpus_segment, corpus_decision, match_id, actions, child_visits, win_check, proven, best, q
                           FROM tb_visit_decisions d JOIN tb_visit_runs r USING (run_id)
                           WHERE r.name = ANY(%s) AND corpus_decision IS NOT NULL
                           ORDER BY corpus_segment, corpus_decision""", (names,))
            for segment, decision, match, acts, visits, win_check, proven, chosen, q in cur:
                order, sorted_keep = sorted_keeps[segment]
                at = np.searchsorted(sorted_keep, decision)
                if at == len(sorted_keep) or sorted_keep[at] != decision:
                    continue  # not a training row of the split
                row = starts[segment] + order[at]
                if seen[row]:
                    raise ValueError(f"decision {segment}/{decision} labelled by more than one run")
                seen[row] = True
                total = float(sum(visits))
                actions[n].fill(-1)
                probs[n].fill(0)
                if win_check or proven == 1 or total <= 0:
                    actions[n, 0], probs[n, 0] = chosen, 1.0
                else:
                    actions[n, :len(acts)] = acts
                    probs[n, :len(acts)] = np.asarray(visits, dtype=np.float32) / total
                rows[n] = row
                matches[n] = -1 if match is None else match
                best[n] = chosen
                # proven / win-check roots: the exact solved value, not the averaged backup
                root_q[n] = 1.0 if (win_check or proven == 1) else -1.0 if proven == -1 else q
                n += 1
    return VisitLabels(rows[:n], actions[:n], probs[:n], best[:n], matches[:n], root_q[:n])


def soft_tensor(actions, probs, views, device):
    """(rows, 677) visit targets in each row's D4 view."""
    mapped = np.where(actions >= 0, POLICY_TARGETS[views[:, None], np.maximum(actions, 0)], 0)
    target = torch.zeros((len(actions), ACTIONS), device=device)
    target.scatter_add_(1, torch.from_numpy(mapped.astype(np.int64)).to(device), torch.from_numpy(probs).to(device))
    return target
