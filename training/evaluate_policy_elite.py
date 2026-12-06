"""Compare policy variants on held-out games between two directly rated elite aspects."""
from collections import defaultdict
from hashlib import sha256 as digest
from pathlib import Path

import numpy as np
import torch

from paths import MEDIATOR
from policy_ablation_data import GOD_CODES, canonical_engine, checked, fresh_pairs, load_rows, new_pairs, old_pairs
from policy_ablation_data import read_json, sha256, write_json
from train_policy_ablation import VARIANTS, build_model, evaluate, export


ELITE_QUANTILE = 0.75


def elite_ratings(ladder):
    elos = {}
    by_god = defaultdict(list)
    for row in ladder["aspects"]:
        if row["status"] == "rated" and row["elo"] is not None:
            god = GOD_CODES[row["god_id"]]
            rating = float(row["elo"])
            elos[canonical_engine(row["engine"]), god] = rating
            by_god[god].append(rating)
    cutoffs = {god: float(np.quantile(ratings, ELITE_QUANTILE)) for god, ratings in by_god.items()}
    if set(cutoffs) != set(GOD_CODES):
        raise ValueError("Expected direct ladder cutoffs for twelve gods")
    return {aspect for aspect, elo in elos.items() if elo >= cutoffs[aspect[1]]}, cutoffs


def elite_panel(run, old_glub, scratch):
    root = run.parent
    data_path = root / "data-manifest.json"
    data = read_json(data_path)
    ladder = read_json(checked(Path(data["ladder"]), data["ladder_sha256"]))
    elite, cutoffs = elite_ratings(ladder)
    fresh = root / "replays"
    _, val, _ = load_rows(old_glub, scratch, fresh)
    pairs = (old_pairs(old_glub / "data/glub-61-corpus"), new_pairs(scratch, MEDIATOR),
             fresh_pairs(fresh, data["fresh_replay_manifest"]["files"]["games.jsonl"]))
    segments, selected = [], []
    for rows, games in zip(val, pairs, strict=True):
        game_ids = [
            game for game, engines, gods in games
            if all((canonical_engine(name), god) in elite for name, god in zip(engines, gods, strict=True))
        ]
        mask = np.isin(rows["game"], game_ids)
        segment = rows[mask]
        selected.append(segment)
        segments.append({"games": int(len(np.unique(segment["game"]))), "rows": len(segment),
                         "selected_indices_sha256": digest(np.packbits(mask)).hexdigest()})
    rows = np.concatenate(selected)
    if not len(rows):
        raise ValueError("The elite game rule selected no held-out rows")
    summary = {
        "rule": "Both engine-god aspects meet the 75th percentile of directly rated ladder aspects for their own god",
        "rating_source_sha256": data["ladder_sha256"], "cutoff_by_god_code": cutoffs,
        "data_manifest_sha256": sha256(data_path),
        "segments": segments, "games": sum(s["games"] for s in segments), "rows": len(rows),
        "d4_classes": len(np.unique(rows["key"])),
    }
    (run / "elite-models").mkdir(exist_ok=True)
    write_json(run / "elite-panel.json", summary)
    return rows, summary


def compare_elite(run, old_glub, scratch):
    rows, panel = elite_panel(run, old_glub, scratch)
    recipe = read_json(run / "run-manifest.json")
    if recipe["data_manifest_sha256"] != panel["data_manifest_sha256"]:
        raise ValueError("Elite validation panel and the trained models use different data")
    epoch = recipe["epochs"]
    panel_hash = sha256(run / "elite-panel.json")
    checkpoints = {v.name: run / v.name / "last.pth" for v in VARIANTS}
    checkpoint_hashes = {name: sha256(path) for name, path in checkpoints.items()}
    result_path = run / "elite-results.json"
    if result_path.exists():
        cached = read_json(result_path)
        if (len(cached) != len(VARIANTS) or any(
                row["variant"] != variant.name or row["checkpoint_epoch"] != epoch
                or row["checkpoint_sha256"] != checkpoint_hashes[variant.name]
                or row["elite_panel_sha256"] != panel_hash
                for row, variant in zip(cached, VARIANTS, strict=True))):
            raise ValueError("Cached elite results are from another panel or checkpoint")
        for row in cached:
            checked(run / "elite-models" / row["variant"] / "santorini_evaluator.pt", row["torchscript_sha256"])
        return cached
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    results = []
    for variant in VARIANTS:
        checkpoint = checkpoints[variant.name]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["completed"] != epoch:
            raise ValueError(f"{variant.name} is missing its epoch {epoch} checkpoint")
        model = build_model(variant).to(device, memory_format=torch.channels_last)
        model.load_state_dict(state["model"])
        losses = evaluate(model, rows, device)["all"]
        directory = run / "elite-models" / variant.name
        directory.mkdir(exist_ok=True, parents=True)
        artifact = export(run / "elite-models", variant,
                          {"epoch": epoch, "weights": state["model"], "validation": {"elite": losses}},
                          rows, device)
        artifact.pop("best_epoch")
        artifact.update(checkpoint_epoch=epoch, checkpoint_sha256=checkpoint_hashes[variant.name],
                        elite_panel_sha256=panel_hash)
        results.append(artifact)
    write_json(result_path, results)
    return results
