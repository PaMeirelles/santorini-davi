# Magnus match decisions

## 13.0.0 — accepted 2026-12-21

Accepted over Davi 12.2.0 Gala at the user's direction. The node-clock test
was stopped after 512 games (294–218, 57.42%, +52.0 Elo [22, 83]).
The test used 1,500,000 nodes per side and color-swapped balanced starts.
Full replay log: mediator/logs/magnus-13.0.0-vs-gala-12.2.0-nodeclock1.5M-balanced.jsonl.

The executable is Gala 12.2.0; SHA-256
`01d2a12d8195d8386be4a4690acde3034d789d51f17e155732a809963b21271c`.
The Magnus 50% root-value / 50% result model is epoch 17; SHA-256
`889283126004eaa6decb543baa2e9d8c6a9a768a4e6786ad6bf610e0ae1af376`.
The registered build and model are in the mediator's Davi/Magnus/13.0.0 directory.

Superseded by 13.0.2 on 2026-12-23.

## 13.0.2 — Davi 13, accepted 2026-12-23

The value target is the 3,200-visit root value alone, with no game result mixed in.
It is the `magnus100` arm of `train_keyd.py` (labelled 13.0.1 there) at its last epoch, 24.
13.0.1 itself is epoch 2, picked by validation against game results, and is undertrained.

| Match | Games | Sweeps | Elo |
| --- | --- | --- | --- |
| vs Gala 12.2.0, node clock 1.5M | 176, stopped early | 28-8 | +80 [35, 128] |
| vs 13.0.0 (50% blend, epoch 17) | 600 | 59-31 | +32 [11, 54] |
| vs 13.0.3 (70% blend) | 386, stopped early | 34-29 at 371 games | +9 [-20, 39] at 371 games |
| vs 13.0.4 (90% blend, solved positions exact) | 933, stopped early | 66-69 | -2 [-19, 15] at 920 games |

13.0.4 was level after 9 hours (sweeps SPRT undecided), so the simpler target was kept.
The blends stay on `experiment/magnus70` and `experiment/magnus90`, not merged.

Same executable as Gala 12.2.0 (SHA-256 above). Model SHA-256
`2b285bfa792f38cd934b61388a7618c87db3db9c6b936eae2a77106eb6dc990d`.
The registered build and model are in the mediator's Davi/Magnus/13.0.2 directory.

Superseded by 13.1.0 on 2026-12-27.

## 13.1.0 — top Davi, accepted 2026-12-27

The recipe and executable of 13.0.2, trained on 19.27 million decisions, 64% more. The added ones come from games
stored after the frozen corpus and are labelled by 13.0.2 at 3,200 visits; the frozen corpus keeps Lord's labels.
Trained by `train_extended.py`, last epoch (24), packaged by `package_extended.py`.

| Match | Games | Sweeps | Elo |
| --- | --- | --- | --- |
| vs 13.0.2, node budgets p50, widowmaker21-balanced24x100-2blocks | 489, stopped by the sweeps SPRT (H1 53.75%) | 63-20 | about +60, flattered by the early stop |

No timed match was played. Epoch 24 against 13.0.2 on held-out games: added games policy 0.9727 (0.9845), value
0.4249 (0.4411); frozen games policy 1.1038 (1.1025), value 0.5772 (0.5944).

Same executable as 13.0.2. Model SHA-256
`c70a0e8d1dd82e2102096cc89e892c63436704731e570a34f8f150ff5e5c6a1f`.
The registered build and model are in the mediator's Davi/Magnus/13.1.0 directory.
