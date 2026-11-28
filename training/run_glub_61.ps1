param(
    [Parameter(Mandatory)]
    [ValidateSet('Prepare', 'Train')]
    [string]$Phase
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$env:DAVI_CORPUS = Join-Path $repo 'data/glub-61-corpus'
$env:DAVI_SAGE_RUN = Join-Path $repo 'data/glub-61-context'
$env:PYTHONUNBUFFERED = '1'
$run = Join-Path $repo 'data/glub-61-run'
New-Item -ItemType Directory -Force -Path $run | Out-Null
$python = (Get-Command python.exe -ErrorAction Stop).Source
Set-Location -LiteralPath $repo

function Invoke-GlubPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
}

Start-Transcript -Path (Join-Path $run "$($Phase.ToLowerInvariant()).log") -Append
try {
    if ($Phase -eq 'Prepare') {
        Invoke-GlubPython training/raven_pipeline.py --all-postgres --prepare-only
        Invoke-GlubPython -c 'import sys; sys.path.insert(0, "training"); import raven_pipeline as r; r.split_data(r.HERE / "samples.bin", {})'
        Invoke-GlubPython -c 'import sys; sys.path.insert(0, "training"); from prepare_context import prepare_context_data; prepare_context_data(require_frozen=False)'
        Invoke-GlubPython training/train_glub.py prepare
    } else {
        if (-not (Test-Path -LiteralPath (Join-Path $run 'prepared-data.json'))) {
            throw 'Glub 6.1 training data preparation has not completed'
        }
        Invoke-GlubPython training/train_glub.py train
    }
} finally {
    Stop-Transcript
}
