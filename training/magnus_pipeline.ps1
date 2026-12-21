# Magnus unattended pipeline (2026-12-20): wait for lab #120's training, package both arms into
# Gala 12.2.0's exe, then play each against Davi_12.2.0_Gala at node clock 1.5M (same setup as lab #119).
# Every step is idempotent: rerun the lab experiment after a reboot and it picks up where it stopped
# (training itself is resumed with `lab resume 120` / rerunning train_keyd.py on the same run dir).
$ErrorActionPreference = 'Stop'
$magnus = 'C:\Users\rafae\CLionProjects\santorini-davi-magnus'
$run = "$magnus\data\magnus\train-full"
$trainTree = 'C:\Users\rafae\CLionProjects\santorini-davi-magnus-train'  # detached at ace8278: the commit the run manifest records
$med = 'C:\Users\rafae\PycharmProjects\santoriniMediator'
$medPy = "$med\.venv\Scripts\python.exe"
$gala = "$med\engines\Davi\Gala\12.2.0"
$offsets = 'C:\Users\rafae\CLionProjects\santorini-davi-keyd\data\keyd\ladder-20261207T122120Z'

function Say($m) { Write-Output ("{0:yyyy-MM-dd HH:mm} {1}" -f (Get-Date), $m) }

# 1. training: wait for #120; if it is gone without results (e.g. reboot), resume it here.
while (-not (Test-Path "$run\results.json")) {
    $alive = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train_keyd\.py.*train-full' }
    if (-not $alive) {
        Say 'training not running and not finished: resuming it inside the pipeline'
        Push-Location $trainTree
        & python -u training/train_keyd.py $run --offsets $offsets --variants magnus50 magnus100 --epochs 24
        if ($LASTEXITCODE -ne 0) { throw "training exited $LASTEXITCODE" }
        Pop-Location
    } else { Start-Sleep 300 }
}
Say 'NOTIFY Magnus training done; packaging 13.0.0 and 13.0.1'
& python "$magnus\training\keyd_report.py" "$run"

# 2. package: Gala 12.2.0 exe + the arm's best-epoch network, registered in registry.json.
$arms = @(@{ Variant = 'magnus50'; Engine = 'Davi_13.0.0_Magnus'; Version = '13.0.0'; Mix = 0.5 },
          @{ Variant = 'magnus100'; Engine = 'Davi_13.0.1_Magnus'; Version = '13.0.1'; Mix = 1.0 })
foreach ($a in $arms) {
    $dir = "$med\engines\Davi\Magnus\$($a.Version)"
    New-Item -ItemType Directory -Force $dir | Out-Null
    Copy-Item "$gala\Davi_12.2.0_Gala.exe" "$dir\$($a.Engine).exe" -Force
    Copy-Item "$run\$($a.Variant)\santorini_evaluator.pt" "$dir\santorini_evaluator.pt" -Force
    $env:MAGNUS_DIR = $dir; $env:MAGNUS_ENGINE = $a.Engine; $env:MAGNUS_VARIANT = $a.Variant; $env:MAGNUS_MIX = "$($a.Mix)"; $env:MAGNUS_RUN = $run
    @'
import hashlib, json, os
from pathlib import Path
d, eng, var, mix, run = Path(os.environ["MAGNUS_DIR"]), os.environ["MAGNUS_ENGINE"], os.environ["MAGNUS_VARIANT"], float(os.environ["MAGNUS_MIX"]), Path(os.environ["MAGNUS_RUN"])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
res = next(r for r in json.loads((run / "results.json").read_text()) if r["variant"] == var)
exe, pt = d / f"{eng}.exe", d / "santorini_evaluator.pt"
(d / "build.json").write_text(json.dumps({
    "engine": eng, "parent": "Davi_12.2.0_Gala",
    "change": f"Magnus: network retrained on Mirage 11.3.0's recipe with value target (1-{mix})*result + {mix}*3200-visit root q; exe = Gala 12.2.0",
    "torchscript_sha256": sha(pt), "executable_sha256": sha(exe), "network_from": str(run / var),
    "best_epoch": res["best_epoch"], "validation": res["validation"]["all"], "branch": "davi-magnus"}, indent=2))
reg_path = Path(r"C:\Users\rafae\PycharmProjects\santoriniMediator\engines\registry.json")
reg = json.loads(reg_path.read_text(encoding="utf-8"))
reg[eng] = {"path": f"Davi/Magnus/{d.name}/{eng}.exe", "sha256": sha(exe), "files": {"santorini_evaluator.pt": sha(pt)}}
reg_path.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8")
print("registered", eng, "best epoch", res["best_epoch"])
'@ | & $medPy -
    if ($LASTEXITCODE -ne 0) { throw "packaging $($a.Engine) failed" }
}

# 3. games: each arm vs Gala 12.2.0, node clock 1.5M evals/side, balanced 2blocks, 300 starts x 2 colours.
Push-Location $med
foreach ($a in $arms) {
    $out = "logs/magnus-$($a.Version)-vs-gala-12.2.0-nodeclock1.5M-balanced.jsonl"
    Say "NOTIFY starting $($a.Engine) vs Davi_12.2.0_Gala ($out)"
    & $medPy -m play.nodeclock --pairs "$($a.Engine):Davi_12.2.0_Gala" --nodeclock-engines $a.Engine Davi_12.2.0_Gala --node-clock 1500000 --positions widowmaker21-balanced24x100-2blocks --limit 300 --seed 23 --workers 2 --out $out
    if ($LASTEXITCODE -ne 0) { throw "match $($a.Engine) exited $LASTEXITCODE" }
    $summary = & $medPy analysis/results/timecontrol/nodeclock_summary.py $out $a.Engine Davi_12.2.0_Gala | Out-String
    Say "NOTIFY $($a.Engine) vs Gala done: $($summary.Trim() -replace '\s+', ' ')"
}
Pop-Location
Say 'NOTIFY Magnus pipeline complete (games are in logs/*.jsonl; import to PostgreSQL still to do)'
