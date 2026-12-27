"""Package epoch 24 of the extended run (train_extended.py) as Davi 13.1.0 Magnus: the executable of 13.0.2, the new network."""
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MED = Path(r"C:\Users\rafae\PycharmProjects\santoriniMediator")
RUN = ROOT / "data/extended/train"
NAME = "Davi_13.1.0_Magnus"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


result = json.loads((RUN / "results.json").read_text())
manifest = json.loads((RUN / "run-manifest.json").read_text())
if result["epoch"] != 24:
    raise SystemExit("Expected epoch 24 export")
dest = MED / "engines/Davi/Magnus/13.1.0"
dest.mkdir(parents=True, exist_ok=True)
exe, model = dest / f"{NAME}.exe", dest / "santorini_evaluator.pt"
shutil.copy2(MED / "engines/Davi/Magnus/13.0.2/Davi_13.0.2_Magnus.exe", exe)
shutil.copy2(RUN / "magnus100/santorini_evaluator.pt", model)
if sha(model) != result["torchscript_sha256"]:
    raise SystemExit("Model hash mismatch")
build = dict(engine=NAME, parent="Davi_13.0.2_Magnus",
             change="same recipe and executable as 13.0.2; trained on 64% more decisions, the added ones labelled by 13.0.2 (3200 visits); epoch 24",
             source_commit=manifest["source_commit"], data_manifest_sha256=manifest["data_manifest_sha256"],
             executable_sha256=sha(exe), torchscript_sha256=sha(model), training_run=str(RUN), validation=result["validation"])
(dest / "build.json").write_text(json.dumps(build, indent=2), encoding="utf8")
registry = MED / "engines/registry.json"
text = registry.read_text(encoding="utf8")
match = re.search(r'"engines"\s*:\s*\{', text)
if not match:
    raise SystemExit("Missing engines registry")
start = match.end() - 1
engines, length = json.JSONDecoder().raw_decode(text[start:])
entry = dict(path=f"Davi/Magnus/13.1.0/{NAME}.exe", sha256=sha(exe), files={"santorini_evaluator.pt": sha(model)})
if NAME in engines:
    if engines[NAME] != entry:
        raise SystemExit("Conflicting registered build")
else:
    end = start + length - 1
    addition = ",\n  " + json.dumps(NAME) + ": " + json.dumps(entry, indent=2).replace("\n", "\n  ") + "\n "
    updated = text[:end].rstrip() + addition + text[end:]
    json.loads(updated)
    tmp = registry.with_suffix(".magnus.tmp")
    tmp.write_text(updated, encoding="utf8")
    tmp.replace(registry)
print("Registered", NAME, sha(exe), sha(model))
