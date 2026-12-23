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
