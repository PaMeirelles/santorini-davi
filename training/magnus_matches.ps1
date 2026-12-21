# Magnus node-clock matches vs Davi_12.2.0_Gala (the match stage of magnus_pipeline.ps1, rerun after its
# registry bug). 13.0.0 = mix 0.5 best epoch 17; 13.0.2 = mix 1.0 last epoch 24 (13.0.1, its z-selected
# epoch 2, is undertrained and not played). Resumable: play.nodeclock skips games already in the log.
$ErrorActionPreference = 'Stop'
$med = 'C:\Users\rafae\PycharmProjects\santoriniMediator'
$medPy = "$med\.venv\Scripts\python.exe"
Set-Location $med
foreach ($v in '13.0.0', '13.0.2') {
    $eng = "Davi_${v}_Magnus"
    $out = "logs/magnus-$v-vs-gala-12.2.0-nodeclock1.5M-balanced.jsonl"
    Write-Output "NOTIFY starting $eng vs Davi_12.2.0_Gala"
    & $medPy -m play.nodeclock --pairs "${eng}:Davi_12.2.0_Gala" --nodeclock-engines $eng Davi_12.2.0_Gala --node-clock 1500000 --positions widowmaker21-balanced24x100-2blocks --limit 300 --seed 23 --workers 2 --out $out
    if ($LASTEXITCODE -ne 0) { throw "match $eng exited $LASTEXITCODE" }
    $s = & $medPy analysis/results/timecontrol/nodeclock_summary.py $out $eng Davi_12.2.0_Gala | Out-String
    Write-Output "NOTIFY $eng vs Gala done: $($s.Trim() -replace '\s+', ' ')"
}
