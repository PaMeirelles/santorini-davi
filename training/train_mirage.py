"""Mirage A/B: fine-tune Lord 10.0.0 on its relabelled training rows, visit targets vs one-hot.

Rows: the training decisions of Lord's frozen corpus that tuning/mirage_record.py searched (run
mirage-rec-1, 3200 visits, Lord_D), joined by corpus_decision (fresh replays = segment 2 of
split.npz). 10% of the recorded matches (match_id % 10 == 0) are held out. Each arm trains on
the same mix: every remaining relabelled row plus as many random other training rows (one-hot,
as in Lord's training) so the rest of the corpus is not forgotten; same order, D4 views, seed,
optimizer state (Lord's, continued) and learning rate. Only the policy target of the relabelled
rows differs:
    soft      normalized root visit counts; one-hot on the search's choice for win-check answers
              and proven wins
    onehot    the played move (control: more training on the same strong-game rows)
Value targets are unchanged (game result).

Reports per arm and for Lord itself: on the held-out relabelled decisions, cross-entropy to the
visit targets and top-1 agreement with the search's choice and with the played move; on Lord's
validation split, the usual one-hot policy CE and value loss.

Batch-norm running statistics stay Lord's unless --bn train (they otherwise drift to the fine-tune
mix and move the value output even when only the policy head trains). --value-weight scales the value loss (0: policy loss only); --train policy-head freezes the trunk
and value head, so the value output stays exactly Lord's.

Usage: python train_mirage.py RUN [--passes 3] [--lr 3e-4] [--arms soft onehot]
       [--value-weight 1] [--train all|policy-head]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bis_replays import POLICY_TARGETS
from compact_policy_rows import COMPACT, oriented
from keyd_weights import FROZEN, OLD_GLUB, SCRATCH
from paths import REPO
from policy_ablation_data import checked, load_rows, read_json, sha256, write_json
from train_keyd import BY_NAME, Variant
from train_policy_ablation import BATCH, SEED, build_model, evaluate, event, export, tensorize

sys.path.insert(0, str(REPO / "tuning"))
from visit_store import connect  # noqa: E402

LORD_RUN = REPO.parent / "santorini-davi-keyd/data/lord/train-wide2"
LORD = BY_NAME["wide2-long"]
ACTIONS = 677
K = 64  # max children per decision (44 seen)


def arm_variant(arm):
    # The control is Lord trained further by Lord's own method: a Lord patch, not a Mirage.
    if arm == "soft":
        return Variant("mirage-soft", "11.0.0", "none", small=True, weighted=False, codename="Mirage", trunk=LORD.trunk)
    return Variant("lord-onehot", "10.0.1", "none", small=True, weighted=False, codename="Lord", trunk=LORD.trunk)


def load_labels(run_name, segment_start, keep):
    """Visit labels keyed by global training row id."""
    conn = connect()
    with conn.cursor() as cur:
        cur.execute("""SELECT corpus_decision, match_id, actions, child_visits, win_check, proven, best
                       FROM tb_visit_decisions d JOIN tb_visit_runs r USING (run_id)
                       WHERE r.name = %s AND corpus_decision IS NOT NULL""", (run_name,))
        rows = cur.fetchall()
    order = np.argsort(keep)
    sorted_keep = keep[order]
    ids, matches, actions, probs, best = [], [], [], [], []
    for decision, match, acts, visits, win_check, proven, chosen in rows:
        at = np.searchsorted(sorted_keep, decision)
        if at == len(sorted_keep) or sorted_keep[at] != decision:
            continue  # not in the training split
        a = np.full(K, -1, dtype=np.int16)
        p = np.zeros(K, dtype=np.float32)
        total = float(sum(visits))
        if win_check or proven == 1 or total <= 0:
            a[0], p[0] = chosen, 1.0
        else:
            a[:len(acts)] = acts
            p[:len(acts)] = np.asarray(visits, dtype=np.float32) / total
        ids.append(segment_start + order[at])
        matches.append(match)
        actions.append(a)
        probs.append(p)
        best.append(chosen)
    return (np.asarray(ids, dtype=np.int64), np.asarray(matches), np.stack(actions), np.stack(probs),
            np.asarray(best, dtype=np.int64))


def soft_tensor(actions, probs, views, device):
    """(rows, 677) visit targets in each row's D4 view."""
    mapped = np.where(actions >= 0, POLICY_TARGETS[views[:, None], np.maximum(actions, 0)], 0)
    target = torch.zeros((len(actions), ACTIONS), device=device)
    target.scatter_add_(1, torch.from_numpy(mapped.astype(np.int64)).to(device),
                        torch.from_numpy(probs).to(device))
    return target


@torch.inference_mode()
def holdout_metrics(model, packed, ids, actions, probs, best, device):
    model.eval()
    sums = np.zeros(4)
    for begin in range(0, len(ids), 4096):
        sl = slice(begin, begin + 4096)
        views = np.zeros(len(ids[sl]), dtype=np.uint8)
        rows = oriented(packed[ids[sl]], views)
        x, _, played = tensorize(rows, device)
        logits, _ = model(x)
        target = soft_tensor(actions[sl], probs[sl], views, device)
        logp = F.log_softmax(logits, 1)
        top = logits.argmax(1)
        sums += [float(-(target * logp).sum(1).sum()), float((top == torch.from_numpy(best[sl]).to(device)).sum()),
                 float((top == played).sum()), float(F.cross_entropy(logits, played, reduction="sum"))]
    n = len(ids)
    return {"rows": n, "visit_ce": sums[0] / n, "top1_vs_search": sums[1] / n, "top1_vs_played": sums[2] / n,
            "played_ce": sums[3] / n}


def train(model, optimizer, arm, packed, train_ids, label_of, actions, probs, passes, device, run, value_weight=1.0,
          freeze_bn=True):
    model.train()
    if freeze_bn:  # keep Lord's batch-norm statistics: the fine-tune mix is not Lord's row distribution
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
    rng = np.random.default_rng(SEED)
    total = passes * len(train_ids)
    done = 0
    for p in range(passes):
        order = train_ids[rng.permutation(len(train_ids))]
        views_all = rng.integers(0, 8, size=len(order)).astype(np.uint8)
        torch.cuda.manual_seed(SEED + p)
        for begin in range(0, len(order), BATCH):
            ids = order[begin:begin + BATCH]
            views = views_all[begin:begin + BATCH]
            x, yv, yp = tensorize(oriented(packed[ids], views), device)
            optimizer.zero_grad(set_to_none=True)
            policy, value = model(x)
            value_loss = F.binary_cross_entropy_with_logits(value, yv)
            ce = F.cross_entropy(policy, yp, reduction="none")
            labelled = label_of[ids]
            if arm == "soft" and (labelled >= 0).any():
                sel = np.flatnonzero(labelled >= 0)
                target = soft_tensor(actions[labelled[sel]], probs[labelled[sel]], views[sel], device)
                soft_ce = -(target * F.log_softmax(policy[torch.from_numpy(sel).to(device)], 1)).sum(1)
                ce = ce.index_copy(0, torch.from_numpy(sel).to(device), soft_ce)
            (value_weight * value_loss + ce.mean()).backward()
            optimizer.step()
            done += len(ids)
        print(f"PROGRESS {done}/{total} {arm} pass {p + 1}", flush=True)
        event(run, "pass_complete", arm=arm, rows=done)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--visits", default="mirage-rec-1")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--arms", nargs="+", default=["soft", "onehot"], choices=["soft", "onehot"])
    ap.add_argument("--validation-rows", type=int, default=0, help="0 = Lord's whole validation split")
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--train", choices=["all", "policy-head"], default="all")
    ap.add_argument("--bn", choices=["frozen", "train"], default="frozen",
                    help="frozen: batch-norm running statistics stay Lord's")
    args = ap.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain", "training", "tuning"], cwd=REPO, text=True).strip():
        ap.error("Commit the training code first: the run records the source commit")
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    frozen = read_json(FROZEN / "data-manifest.json")
    train_arrays, val, _ = load_rows(OLD_GLUB, SCRATCH, FROZEN / "replays")
    with np.load(checked(FROZEN / "split.npz", frozen["split_sha256"])) as split:
        keeps = [split[f"segment_{i}"] for i in range(3)]
    packed_meta = read_json(FROZEN / "compact-rows.json")
    packed = np.load(checked(FROZEN / "compact-rows.npy", packed_meta["sha256"]))
    if packed.dtype != COMPACT or len(packed) != frozen["rows"]:
        raise ValueError("Unexpected compact training array layout")
    validation = np.concatenate(val)
    if args.validation_rows:
        pick = np.sort(np.random.default_rng(SEED).choice(len(validation), args.validation_rows, replace=False))
        validation = validation[pick]

    ids, matches, actions, probs, best = load_labels(args.visits, len(keeps[0]) + len(keeps[1]), keeps[2])
    held = matches % 10 == 0
    label_of = np.full(len(packed), -1, dtype=np.int64)
    label_of[ids[~held]] = np.flatnonzero(~held)
    rng = np.random.default_rng(SEED)
    others = np.setdiff1d(rng.choice(len(packed), 2 * (~held).sum(), replace=False), ids)[:(~held).sum()]
    train_ids = np.concatenate([ids[~held], others])
    ho = (ids[held], actions[held], probs[held], best[held])

    recipe = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
              "visits_run": args.visits, "lord": str(LORD_RUN), "lord_sha256": sha256(LORD_RUN / "wide2-long/last.pth"),
              "relabelled_train_rows": int((~held).sum()), "other_rows": len(others),
              "holdout_rows": int(held.sum()), "holdout": "match_id % 10 == 0",
              "passes": args.passes, "lr": args.lr, "value_weight": args.value_weight, "train": args.train, "bn": args.bn, "batch": BATCH, "seed": SEED,
              "optimizer": "Lord's Adam state continued", "validation_rows": len(validation)}
    write_json(run / "run-manifest.json", recipe)
    event(run, "training_started", **recipe)
    print(recipe, flush=True)

    lord_state = torch.load(LORD_RUN / "wide2-long/last.pth", map_location=device, weights_only=True)
    results = {}
    lord = build_model(LORD).to(device, memory_format=torch.channels_last)
    lord.load_state_dict(lord_state["best"]["weights"])
    results["lord"] = {"holdout": holdout_metrics(lord, packed, *ho, device), "validation": evaluate(lord, validation, device)["all"]}
    print("RESULT lord " + str(results["lord"]), flush=True)
    for arm in args.arms:
        variant = arm_variant(arm)
        model = build_model(variant).to(device, memory_format=torch.channels_last)
        model.load_state_dict(lord_state["best"]["weights"])
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True)
        optimizer.load_state_dict(lord_state["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        if args.train == "policy-head":
            for name, param in model.named_parameters():
                param.requires_grad_(name.startswith("policy_head."))
        started = time.monotonic()
        train(model, optimizer, arm, packed, train_ids, label_of, actions, probs, args.passes, device, run,
              args.value_weight, args.bn == "frozen")
        metrics = {"holdout": holdout_metrics(model, packed, *ho, device),
                   "validation": evaluate(model, validation, device)["all"], "seconds": time.monotonic() - started}
        (run / variant.name).mkdir(exist_ok=True)  # export writes here
        best = {"epoch": args.passes, "validation": metrics["validation"],
                "weights": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
        metrics["export"] = export(run, variant, best, validation, device)
        results[arm] = metrics
        write_json(run / "results.json", results)
        event(run, "arm_complete", arm=arm, **{k: v for k, v in metrics.items() if k != "export"})
        print(f"RESULT {arm} " + str({k: v for k, v in metrics.items() if k != "export"}), flush=True)
    write_json(run / "results.json", results)


if __name__ == "__main__":
    main()
