"""Install trained Keyd networks as mediator engines: the Bis 8.0.0 executable with each network.

Each variant becomes engines/Davi/<codename>/<version>/Davi_<version>_<codename>.exe (byte-identical to the
registered Davi_8.0.0_Bis exe, search source 2df0486) plus its santorini_evaluator.pt and a
build.json, then `python -m play.run engines --sync` adds it to registry.json and tb_engines.

Usage: python keyd_package.py RUN
"""
import shutil
import subprocess
import sys
from pathlib import Path

from paths import MEDIATOR
from policy_ablation_data import checked, read_json, sha256, write_json

BIS_SEARCH_COMMIT = "2df0486f05591689a29f39b1537c89e665fe4ee8"


def install(source, target, digest):
    if not target.exists():
        temporary = target.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    checked(target, digest)


def package(run):
    recipe = read_json(run / "run-manifest.json")
    results = {r["engine"]: r for r in read_json(run / "results.json")}
    root = MEDIATOR / "engines"
    registry_path = root / "registry.json"
    base = read_json(registry_path)["engines"]["Davi_8.0.0_Bis"]
    executable = checked(root / base["path"], base["sha256"])
    entries = {}
    for spec in recipe["variants"]:
        name = spec["engine"]
        result = results[name]
        folder = root / "Davi" / spec.get("codename", "Keyd") / spec["version"]
        folder.mkdir(parents=True, exist_ok=True)
        target, model = folder / f"{name}.exe", folder / "santorini_evaluator.pt"
        install(executable, target, base["sha256"])
        install(checked(run / spec["name"] / model.name, result["torchscript_sha256"]), model,
                result["torchscript_sha256"])
        write_json(folder / "build.json", {
            **result, "weighting": spec["weighting"],
            "effective_sample_fraction": spec["effective_sample_fraction"],
            "policy_head": ("Neptune design B (1x1 conv to 32 per square, one linear layer)" if spec["small"]
                            else "regular (Davi 8.0.0)"),
            "binary": "Davi_8.0.0_Bis.exe", "binary_source_commit": BIS_SEARCH_COMMIT,
            "executable_sha256": base["sha256"], "training_source_commit": recipe["source_commit"],
            "training_run": str(run), "training_recipe_sha256": sha256(run / "run-manifest.json"),
            "ladder": recipe["ladder"], "ladder_sha256": recipe["ladder_sha256"],
            **({"visit_targets_run": spec["visits"], "visit_target_rows": spec["visit_target_rows"],
                "visit_targets_sha256": spec["visit_targets_sha256"]} if spec.get("visits") else {}),
        })
        entries[name] = {"path": target.relative_to(root).as_posix(), "sha256": base["sha256"],
                         "files": {model.name: result["torchscript_sha256"]}}
    # The mediator's own registration adds the new folders to registry.json and tb_engines.
    subprocess.run([str(MEDIATOR / ".venv/Scripts/python.exe"), "-m", "play.run", "engines", "--sync"],
                   cwd=MEDIATOR, check=True)
    registry = read_json(registry_path)["engines"]
    wrong = [n for n, e in entries.items() if {k: registry.get(n, {}).get(k) for k in e} != e]
    if wrong:
        raise ValueError(f"Registry entries differ from the installed builds: {wrong}")
    print("Registered " + ", ".join(entries), flush=True)


if __name__ == "__main__":
    package(Path(sys.argv[1]).resolve())
