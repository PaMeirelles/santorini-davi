@echo off
rem Keyd control matches (8.1.4 Bis was renamed Davi 9.0.0 Knight on 2026-12-07): 9.0.1 Keyd vs Knight (small head + Elo weighting vs regular head, same data and
rem schedule), then 8.1.4 Bis vs 8.0.0 Bis (new data + 24-epoch schedule vs Bis's network). Flat 3000 nodes,
rem 2blocks-vanillaAH, SPRT 0/10 per match, games to PostgreSQL and the JSONL logs.
rem Usage: keyd_matches.cmd [report]   (report prints both scores without playing)
setlocal
cd /d C:\Users\rafae\PycharmProjects\santoriniMediator
set PY=.venv\Scripts\python.exe
set COMMON=--positions positions/glub61-balanced24x100-2blocks-vanillaAH.txt --node-table play/node_budgets/davi-flat3000.json --node-floor 1 --workers 3 --sprt 0 10
set HEAD=--pairs Davi_9.0.1_Keyd:Davi_9.0.0_Knight --out logs/nodematch/keyd-901-vs-814-3000.jsonl
set DATA=--pairs Davi_9.0.0_Knight:Davi_8.0.0_Bis --out logs/nodematch/bis-814-vs-800-3000.jsonl
if /i "%~1"=="report" (
  %PY% play/run.py nodematch %HEAD% %COMMON% --dry-run
  %PY% play/run.py nodematch %DATA% %COMMON% --dry-run
  exit /b 0
)
%PY% -u play/run.py nodematch %HEAD% %COMMON% --report-every 100
%PY% -u play/run.py nodematch %DATA% %COMMON% --report-every 100
