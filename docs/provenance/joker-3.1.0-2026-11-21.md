# Davi 3.1.0 Joker

Search fix only. Same network as Joker 3.0.0 (TorchScript `ec4994cf…0976`,
state dict `fba4012b…ca24`), same input planes, rules and build flags.

## The bug (present in Joker 3.0.0 and the Raven search it inherited)

In `MCTSNode`, a child's `player_to_move` is the turn of the **parent's** board,
i.e. the player who chose the action. Backpropagation adds `v` when
`node->player_to_move == leaf_player`, so `total_value` is stored from the
chooser's perspective, which is already what selection needs. The network value
is from the side to move (`winner_target = board.turn == winner` in
`raven_pipeline.py`).

`get_puct_score` nevertheless negated q when `child.player_to_move !=
parent.player_to_move`. That is true exactly at the first decision of every
turn below the root, so each side's move phase was chosen to maximise the
*other* side's value. Root decisions and builds were unaffected. Effect: the
deeper the search, the more it assumes the opponent will cooperate, and an
opponent's immediate win can be pruned away.

## Fix

`get_puct_score` uses q as stored, with no negation (`engine/src/search.h`). The
root score and principal-variation extraction did not depend on the flip.

## Verification (Nov 21 2026, RTX 4060 Ti, `go depth N score`)

Both positions are Athena vs Athena, Gray to move. Gray's workers cannot climb, so
Athena's power never triggers.

- **lost_two_threats** `0G0N0N0N0N0N0N3N0N0N0N0N2B3N0N0N0N0N0G0N0N0N0N0N0B0220`:
  Blue on c3 (h2) next to two level-3 squares; Gray can dome only one.
- **must_block_d3** `0G0N0N0N0N0N0N0N0N0N0N0N2B3N0N0N0N0N0G0N0N0N0N0N0B0220`:
  a single level-3 square that Gray must dome.

| sims | 3.0.0 lost | 3.1.0 lost | 3.0.0 must-block | 3.1.0 must-block |
|---|---|---|---|---|
| 50 | -2843 | -9966 | d4c4d3 (blocks) | d4c4d3 |
| 200 | -1168 | -9991 | d4c4d3 | d4c4d3 |
| 1000 | -329 | -9998 | d4c4d3 | d4c4d3 |
| 5000 | **+275** | -9999 | **a1b2a1 (loses)** | d4c4d3 |
| 20000 | | -9999 | | d4c4d3 |

3.0.0 is the released exe from the mediator install. 3.1.0 was built with
`engine\build.cmd` from this commit.

Executable SHA-256 (`Davi_3.1.0_Joker.exe`):
`c963b76aa3588faedb7b8aef3793a7a0f31c27ef3ca2d11027c50d06dbcc5c7b`.
Installed in the mediator as `engines/Davi/Joker/3.1.0/` (registry name
`Davi_3.1.0_Joker`).

## Match

3.1.0 vs 3.0.0, `balanced100`, both colours (200 games), 60 s per side,
10 workers, started Nov 21 2026. Results are in `tb_matches`. Caveat: with 10
concurrent games each engine searched only ~150 simulations/s (about 1,900 when
running alone), which is the low-simulation range where the bug matters least.
