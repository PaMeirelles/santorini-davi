"""Visit-distribution policy targets (Mirage) for rows of the frozen Bis/Knight/Lord corpus.

Labels come from tb_visit_decisions (tuning/mirage_record.py for the fresh replays,
mirage_record_rows.py for any segment) and are joined to training rows by (corpus_segment,
corpus_decision): split.npz's keep array of a segment maps its training rows to its decisions. Target: normalized root visit counts, or one-hot on the
search's choice for win-check answers, proven wins and searches without visits.
"""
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
    def __init__(self, rows, actions, probs, best, matches):
        self.rows, self.actions, self.probs, self.best, self.matches = rows, actions, probs, best, matches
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
    conn = connect()
    with conn.cursor(name="visit_labels") as cur:
        cur.itersize = 50000
        cur.execute("""SELECT corpus_segment, corpus_decision, match_id, actions, child_visits, win_check, proven, best
                       FROM tb_visit_decisions d JOIN tb_visit_runs r USING (run_id)
                       WHERE r.name = ANY(%s) AND corpus_decision IS NOT NULL
                       ORDER BY corpus_segment, corpus_decision""", (names,))
        fetched = list(cur)
    starts = np.cumsum([0] + [len(k) for k in keeps])
    sorted_keeps = []
    for keep in keeps:
        order = np.argsort(keep)
        sorted_keeps.append((order, keep[order]))
    rows, matches, best, seen = [], [], [], set()
    actions = np.full((len(fetched), K), -1, dtype=np.int16)
    probs = np.zeros((len(fetched), K), dtype=np.float32)
    n = 0
    for segment, decision, match, acts, visits, win_check, proven, chosen in fetched:
        order, sorted_keep = sorted_keeps[segment]
        at = np.searchsorted(sorted_keep, decision)
        if at == len(sorted_keep) or sorted_keep[at] != decision:
            continue  # not a training row of the split
        row = int(starts[segment] + order[at])
        if row in seen:
            raise ValueError(f"decision {segment}/{decision} labelled by more than one run")
        seen.add(row)
        total = float(sum(visits))
        if win_check or proven == 1 or total <= 0:
            actions[n, 0], probs[n, 0] = chosen, 1.0
        else:
            actions[n, :len(acts)] = acts
            probs[n, :len(acts)] = np.asarray(visits, dtype=np.float32) / total
        rows.append(row)
        matches.append(-1 if match is None else match)
        best.append(chosen)
        n += 1
    return VisitLabels(np.asarray(rows, dtype=np.int64), actions[:n], probs[:n], np.asarray(best, dtype=np.int64),
                       np.asarray(matches))


def soft_tensor(actions, probs, views, device):
    """(rows, 677) visit targets in each row's D4 view."""
    mapped = np.where(actions >= 0, POLICY_TARGETS[views[:, None], np.maximum(actions, 0)], 0)
    target = torch.zeros((len(actions), ACTIONS), device=device)
    target.scatter_add_(1, torch.from_numpy(mapped.astype(np.int64)).to(device), torch.from_numpy(probs).to(device))
    return target
