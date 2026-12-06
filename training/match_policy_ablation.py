"""Compare the four trained policy variants using the mediator's PostgreSQL runner."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np

from board_symmetry import canonical_board
from paths import MEDIATOR, REPO
from policy_ablation_data import checked, load_rows, read_json, sha256, write_json


GODS = "A12345H789"
BIS_SEARCH_COMMIT = "2df0486f05591689a29f39b1537c89e665fe4ee8"
SEED = 42


def make_positions(args):
    """Pick one unseen D4 class for each ordered matchup in five cyclic offsets."""
    positions_source = MEDIATOR / "positions/glub61-fair24x144-vanillaAH.txt"
    canonical = {}
    pooled = {}
    for line in positions_source.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        _, board, *_ = line.split()
        pooled.setdefault(canonical_board(board[:50]) + board[50] + board[53], board)
        gray, blue = board[51:53]
        if gray in GODS and blue in GODS:
            canonical.setdefault(canonical_board(board[:50]) + board[50:], board)
    primary = set(canonical)
    matchups = [gray + GODS[(index + offset) % len(GODS)] for index, gray in enumerate(GODS)
                for offset in (0, 1, 3, 7, 9)]
    # The published new-god starts reuse vanilla24, which can be exhausted by
    # the training corpus. Add archived worker placements under those god codes.
    for matchup in matchups:
        for geometry, board in pooled.items():
            canonical.setdefault(geometry[:51] + matchup + geometry[51], board[:51] + matchup + board[53])
    keys = np.asarray(sorted(canonical), dtype="S54")
    seen = np.zeros(len(keys), dtype=bool)
    train, val, _ = load_rows(args.old_glub, args.scratch, args.run.parent / "replays")
    for rows in (*(part[::8] for part in train), *val):
        for begin in range(0, len(rows), 100_000):
            batch = rows["key"][begin:begin + 100_000]
            where = np.minimum(np.searchsorted(keys, batch), len(keys) - 1)
            seen[where[keys[where] == batch]] = True
    by_matchup, primary_by_matchup = defaultdict(list), defaultdict(list)
    for key in keys[~seen]:
        board = canonical[key.decode()]
        by_matchup[board[51:53]].append(board)
        if key.decode() in primary:
            primary_by_matchup[board[51:53]].append(board)
    rng = random.Random(SEED)
    selected = []
    for matchup in matchups:
        selected.append(rng.choice(primary_by_matchup[matchup] or by_matchup[matchup]))
    path = args.run / "match-positions.txt"
    payload = "# gods: fixed\n" + "".join(f"P{i:02} {pos}\n" for i, pos in enumerate(selected, 1))
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise ValueError("Saved match starts differ from the current selection")
    path.write_text(payload, encoding="utf-8")
    write_json(args.run / "match-positions.json", {
        "source": str(positions_source), "source_sha256": sha256(positions_source),
        "positions_sha256": sha256(path), "starts": len(selected),
        "d4_distinct_source_classes": len(keys), "source_classes_outside_training_and_validation": int((~seen).sum()),
        "reused_placements_with_new_god_codes": sum(
            canonical_board(p[:50]) + p[50:] not in primary for p in selected),
        "policy": "One unseen D4 class per selected ordered matchup; five starts per god per side",
    })
    print(f"{len(selected)} D4-distinct starts outside training and validation: {path}", flush=True)
    return path


def package(run):
    results = read_json(run / "elite-results.json")
    panel = read_json(run / "elite-panel.json")
    panel_hash = sha256(run / "elite-panel.json")
    recipe = read_json(run / "run-manifest.json")
    data_manifest = run.parent / "data-manifest.json"
    checked(data_manifest, recipe["data_manifest_sha256"])
    data = read_json(data_manifest)
    if (len(results) != 4 or len({result["engine"] for result in results}) != 4
            or any(result["validation"]["elite"]["rows"] != panel["rows"]
                   or result["checkpoint_epoch"] != recipe["epochs"]
                   or result["elite_panel_sha256"] != panel_hash for result in results)
            or recipe["train_rows_per_epoch"] != data["rows"]):
        raise ValueError("Expected four models trained and validated on the full shared corpus")
    registry_path = MEDIATOR / "engines/registry.json"
    registry = read_json(registry_path)
    base = registry["engines"]["Davi_8.0.0_Bis"]
    engine_root = MEDIATOR / "engines"
    executable = checked(engine_root / base["path"], base["sha256"])
    source = read_json(executable.parent / "build.json")
    if not source["source"].endswith("2df0486 on Hope 7.0.0 (c2dbef3)"):
        raise ValueError("Registered Bis build does not match the experiment's search source")
    builds, entries = [], {}
    for result, spec in zip(results, recipe["variants"], strict=True):
        name, model_hash = result["engine"], result["torchscript_sha256"]
        folder = engine_root / "Davi" / "Bis" / spec["version"]
        target = folder / f"{name}.exe"
        model = folder / "santorini_evaluator.pt"
        record = {"path": target.relative_to(engine_root).as_posix(), "sha256": base["sha256"],
                  "files": {model.name: model_hash}}
        previous = registry["engines"].get(name)
        if previous is not None and previous != record:
            raise ValueError(f"{name} already identifies a different build")
        model_source = checked(run / "elite-models" / result["variant"] / model.name, model_hash)
        folder.mkdir(parents=True, exist_ok=True)
        for source_file, dest, digest in ((executable, target, base["sha256"]), (model_source, model, model_hash)):
            if not dest.exists():
                temp = dest.with_suffix(".tmp")
                shutil.copyfile(source_file, temp)
                temp.replace(dest)
            checked(dest, digest)
        build = {**result, "binary_source_commit": BIS_SEARCH_COMMIT, "training_source_commit": recipe["source_commit"],
                 "executable_sha256": base["sha256"], "executable": str(target),
                 "training_recipe_sha256": sha256(run / "run-manifest.json"),
                 "training_provenance_sha256": {
                     key: sha256(run / key) for key in ("reused-controls.json", "packed-continuation.json")
                     if (run / key).exists()
                 }}
        write_json(folder / "build.json", build)
        entries[name] = record
        builds.append(build)
    # Reload after copying models so registration incorporates any other new entries.
    registry = read_json(registry_path)
    if any(registry["engines"].get(name, entry) != entry for name, entry in entries.items()):
        raise ValueError("Candidate registry entries changed while packaging")
    registry["engines"].update(entries)
    updated = registry_path.with_suffix(".policy-ablation.tmp")
    updated.write_text(json.dumps(registry, indent=1) + "\n", encoding="utf-8")
    updated.replace(registry_path)
    write_json(run / "builds.json", builds)
    return [b["engine"] for b in builds]


def summarize(run, names, expected_starts):
    replays = run / "matches.jsonl"
    games = [json.loads(line) for line in replays.read_text(encoding="utf-8").splitlines()]
    by_pair = defaultdict(dict)
    for game in games:
        a, b = game["gray_engine"], game["blue_engine"]
        identity = (game["position"], a, b)
        by_pair[frozenset((a, b))][identity] = game
    results = []
    for a, b in combinations(names, 2):
        pair_games = by_pair[frozenset((a, b))]
        starts = defaultdict(list)
        for game in pair_games.values():
            starts[game["position"]].append(game)
        if len(starts) != expected_starts or any(len(gs) != 2 for gs in starts.values()):
            raise ValueError(f"Incomplete match for {a} vs {b}: {len(pair_games)} saved replay records")
        result_types = [0, 0, 0]
        outcomes = []
        for gs in starts.values():
            wins = sum((g["gray_engine"] == a) == (g["result"] > 0) for g in gs)
            for g in gs:
                if g["result"] == 0:
                    raise ValueError("Expected a decided match")
                result_types[abs(g["result"]) - 1] += 1
            outcomes.append(wins)
        wins_a = sum(outcomes)
        rng = np.random.default_rng(SEED)
        draws = rng.choice(outcomes, size=(20_000, len(outcomes)), replace=True).mean(axis=1) / 2
        results.append({"a": a, "b": b, "wins_a": wins_a, "wins_b": len(pair_games) - wins_a,
                        "sweeps_a": outcomes.count(2), "split_starts": outcomes.count(1), "sweeps_b": outcomes.count(0),
                        "a_win_rate_pair_bootstrap_95pct": np.quantile(draws, [0.025, 0.975]).tolist(),
                        "result_counts_by_code": result_types})
    write_json(run / "match-results.json", results)
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("positions", "elite-panel", "match"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--old-glub", type=Path, default=REPO.parent / "santorini-davi-glub-61")
    parser.add_argument("--scratch", type=Path, default=REPO.parent / "santorini-davi-explore")
    parser.add_argument("--clock", type=float, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.run.mkdir(exist_ok=True, parents=True)
    if args.action == "positions":
        make_positions(args)
        return
    from evaluate_policy_elite import compare_elite, elite_panel

    if args.action == "elite-panel":
        _, panel = elite_panel(args.run, args.old_glub, args.scratch)
        print(json.dumps(panel, indent=2), flush=True)
        return
    print("Evaluating each final-epoch model on the elite holdout", flush=True)
    results = compare_elite(args.run, args.old_glub, args.scratch)
    print(json.dumps(results, indent=2), flush=True)
    starts = args.run / "match-positions.txt"
    position_manifest = read_json(args.run / "match-positions.json")
    checked(starts, position_manifest["positions_sha256"])
    names = package(args.run)
    plan = {"clock": args.clock, "workers": args.workers, "engines": names,
            "positions_sha256": position_manifest["positions_sha256"]}
    plan_file = args.run / "match-plan.json"
    if plan_file.exists() and read_json(plan_file) != plan:
        raise ValueError("Existing match directory was launched with a different recipe")
    write_json(plan_file, plan)
    command = ["cmd.exe", "/d", "/c", "games.cmd", "match", "--engines", *names, "--positions", str(starts),
               "--clock", str(args.clock), "--workers", str(args.workers), "--seed", str(SEED),
               "--replay-log", str(args.run / "matches.jsonl")]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(command, check=True, cwd=MEDIATOR, env=env)
    summarize(args.run, names, position_manifest["starts"])


if __name__ == "__main__":
    main()
