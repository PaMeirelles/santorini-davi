# Davi — MCTS/neural Santorini engine

Davi is the policy/value-network + batched-MCTS family that branched from Paladini
Firefly 8.1.8 (Phoenix → Flux → Raven). **Davi 3.0.0 Joker** is the first Davi 3
release: Raven's network and search, with four extra input planes describing the
turn in progress.

The C++ history up to Raven lives in the engine repo
[`santoriniCpp2025`](https://github.com/PaMeirelles/santoriniCpp2025) (branches
`Phoenix`, `flux`, `raven`, `joker`; tags `davi-2.3.8-raven`, `davi-3.0.0-joker`).
This repo contains the engine source, training pipeline, released weights and
scripts to install Joker, Sage and Route for play.

```
engine/      C++ engine source (36-plane runtime), CMakeLists.txt, build.cmd
training/    corpus builder, context planes, network, training, export, holdout eval
weights/     released networks (plain git; ~37 MB per release) — joker-3.0.0/
play/        install into santoriniMediator, LibTorch/CUDA diagnose tool
docs/        provenance: original ChatGPT experiment READMEs, manifests, scripts
```

## Joker 3.0.0 at a glance

| | |
|---|---|
| Input | 35 planes: Raven's 31 + active worker, movement origin, last build, Prometheus pre-built |
| Network | `SantoriniZeroNet`, 677 policy logits + value, 4,608,646 parameters |
| Corpus | Exactly Raven 2.3.9's: 150,282 games, 7,662,868 train / 1,460,783 validation samples (incl. timeouts/forfeits) |
| Recipe | 15 epochs from scratch, Adam 1e-3, batch 256, seed 42, float32, BCE value + CE policy, equal weights |
| Release | **Epoch 3** checkpoint (user decision, Nov 17 2026), not the last epoch |
| Validation | value loss 0.5121, policy loss 1.0753, value acc 73.68%, policy acc 60.70% |
| Weights | TorchScript `ec4994cf…0976`; state dict `fba4012b…ca24` |

Known limitation inherited from Raven's source: the Prometheus pre-build phase is
unreachable in the engine's state machine.

## Joker 3.1.0 (search fix)

Same network and inputs as 3.0.0. Fixes a PUCT sign error inherited from Raven's
search: every turn-start decision below the root was chosen for the wrong side, so
deeper search increasingly assumed the opponent would cooperate. See
[docs/provenance/joker-3.1.0-2026-11-21.md](docs/provenance/joker-3.1.0-2026-11-21.md).

## Route 5.1.0

Route derives from Sage 4.0.1. It selects up to 32 MCTS leaves and evaluates
them in one GPU forward pass. The root, a narrow tree, or the end of a search
can produce smaller batches. Route uses the Sage 36-plane TorchScript model
and its 677 policy actions.

Run `engine/build.cmd` to build `engine/build/Davi_5.1.0_Route.exe` with
Sage's released model beside it. The release fixes the batch cap at 32.

## Sage 4.0.1

The runtime masks now use post-move occupancy for builds. Apollo can build
on a vacated origin after an ordinary step, and swaps require a free build
square. Minotaur can build beyond the destination after an ordinary step,
while a pushed worker still blocks that square. Hermes can stay and build
when it has a free adjacent square. Ordinary steps and same-level walks
remain available.

This patch uses the Sage 4.0.0 model and the same 677 policy actions.

## Sage 4.0.0

Sage gives Prometheus a pre-move decision at the start of each of its turns.
The search can pass or build beside an eligible worker. If it builds, the
subsequent move must come from a worker adjacent to that build and cannot climb.
The wire format still appends the pre-build square as the fourth square.

The model adds a 36th input plane for pre-move. The Raven 2.3.9 samples already
contain the Prometheus pre-build and pass labels. Sage maps those rows to the
new plane during encoding and reuses the 677 policy actions, the exact frozen
150,282 games, and their existing train and validation splits.

### Build and train

Requires MSVC 2022 x64 and a CUDA LibTorch (default
`santorini2025/extern/libtorch`, override with `LIBTORCH`). The Windows link
forces the `warp_size` symbol to retain the CUDA backend.

```powershell
$env:DAVI_CORPUS = 'path\to\frozen\raven-2.3.9-corpus'
python -B -m unittest discover -s training/tests -v
python training/prepare_context.py
python training/train_joker.py --smoke
powershell -File training/launch.ps1
engine\build.cmd
```

Training uses `data/sage-run` by default (`DAVI_SAGE_RUN` overrides it).
The trainer writes checkpoints and an exported best-validation model under
`artifacts/sage-4.0.0` in the run directory. Create `STOP` there to stop
training. The Sage 4.0.1 branch builds `engine/build/Davi_4.0.1_Sage.exe`.
The build copies the released model by default. Set `DAVI_SAGE_MODEL` to another Sage TorchScript export to
copy it beside the executable.

The archived Joker and Raven checkpoints can still be compared using
`training/compare_holdout.py` with 35 or 31 input planes. Use 36 for Sage.

### Verified when this repo was assembled (Nov 21 2026)

- 15/15 unit tests pass, including C++ ↔ Python context-plane parity on `engine/src`.
- Pointed at the frozen Raven 2.3.9 corpus, `prepare_context.py` reproduces
  `context.bin` bit-for-bit (`96fc6fb8…f226`).
- `train_joker.py --smoke` passes (checkpoint + TorchScript reload).
- `compare_holdout.py` on the released weights reproduces the recorded epoch-3
  validation metrics exactly.
- `engine\build.cmd` rebuilds an executable of identical size to the released one
  (8 bytes differ, i.e. PE timestamp/build id).

## Versioning

Davi 2.x = Raven method (31 planes). Davi 3 = substantive method change (Joker:
context planes). Tag releases `davi-<version>-<name>`, keep each release's
`weights/<name>/manifest.json`, and record executable and model hashes together.
Cypher 3.0.0 (31 planes, normal-result-only corpus) is a sibling experiment and is
not part of this repo.
