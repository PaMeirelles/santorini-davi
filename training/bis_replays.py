"""Bis replay encoding for the 40-plane Apollo and Hermes rules.

Replay and D4 transforms retained from the original Glub/Neptune new-gods preparation.
"""
import numpy as np

from board_symmetry import TRANSFORMS, canonical_board
from policy_ablation_data import ROW

HERMES_SECOND = 3


def split_key(position):
    return canonical_board(position[:50]) + position[50:]


NEIGHBOURS = [[5 * y + x for y in range(r - 1, r + 2) for x in range(c - 1, c + 2)
               if 0 <= y < 5 and 0 <= x < 5 and (y, x) != (r, c)]
              for r in range(5) for c in range(5)]


def _level_reach(blocks, start, blocked):
    level, seen, stack = blocks[start], {start}, [start]
    while stack:
        sq = stack.pop()
        for nxt in NEIGHBOURS[sq]:
            if nxt not in seen and nxt not in blocked and blocks[nxt] == level:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def hermes_walks(board, move):
    """The power as the engine plays it: ((from1, x), (from2, y)) with the first walk legal from
    the start and the second legal after it. Prefers a first walk that moves, then text order."""
    own = (0, 1) if board.turn == 1 else (2, 3)
    a, b = board.workers[own[0]], board.workers[own[1]]
    opponents = {board.workers[i] for i in range(4) if i not in own}
    final = {a: a, b: b}
    for f, t in move.relocations:
        final[f] = t
    targets = [final[a], final[b]]
    candidates = []
    for first, second in ((a, b), (b, a)):
        for x, y in (tuple(targets), tuple(reversed(targets))):
            if x in _level_reach(board.blocks, first, opponents | {second}) and \
                    y in _level_reach(board.blocks, second, opponents | {x}):
                text_rank = 0 if (first, x) in move.relocations or first == move.from_sq else 1
                candidates.append(((first == x and second != y), text_rank, (first, x), (second, y)))
    if not candidates:
        raise ValueError("Hermes power has no legal walk order")
    candidates.sort(key=lambda c: c[:2])
    return candidates[0][2], candidates[0][3]


def _context(active=-1, origin=-1, previous=-1, prebuilt=False):
    return (active, origin, previous, int(prebuilt))


def turn_rows(board, move):
    """(position, phase, policy, context) of one turn, in the order the engine decides."""
    from database.models import God
    from game.board import _calculate_push_square
    from game.move import AtlasMove, DemeterMove, HephaestusMove, HermesMove, PrometheusMove

    god = board.gods[0 if board.turn == 1 else 1]
    temp = board.copy()
    out = []
    previous, prebuilt = -1, False
    if god == God.PROMETHEUS:
        second = move.optional_build if move.optional_build is not None else 25
        out.append((temp.position_to_text(), 2, 650 + second, _context()))
        if second != 25:
            temp.blocks[second] += 1
            previous, prebuilt = second, True

    if god == God.HERMES:
        moved = [(f, t) for f, t in move.relocations if f != t]
        level_change = len(moved) == 1 and temp.blocks[moved[0][1]] != temp.blocks[moved[0][0]]
        if level_change:
            f, t = moved[0]
            out.append((temp.position_to_text(), 0, 25 * f + t, _context()))
            temp.workers[temp.workers.index(f)] = t
            out.append((temp.position_to_text(), 1, 625 + move.build_sq, _context(t, f)))
            return out
        (f1, x), (f2, y) = hermes_walks(temp, move)
        out.append((temp.position_to_text(), 0, 25 * f1 + x, _context()))
        temp.workers[temp.workers.index(f1)] = x
        out.append((temp.position_to_text(), HERMES_SECOND, 25 * f2 + y, _context(x, f1)))
        temp.workers[temp.workers.index(f2)] = y
        out.append((temp.position_to_text(), 1, 625 + move.build_sq, _context()))
        return out

    out.append((temp.position_to_text(), 0, 25 * move.from_sq + move.final_sq,
                _context(previous=previous, prebuilt=prebuilt)))
    mover = temp.workers.index(move.from_sq)
    occupant = temp._which_worker_is_here(move.final_sq)
    if god in (God.APOLLO, God.OLD_APOLLO) and occupant is not None:
        temp.workers[occupant] = move.from_sq
    elif god == God.MINOTAUR and occupant is not None:
        temp.workers[occupant] = _calculate_push_square(move.from_sq, move.final_sq)
    temp.workers[mover] = move.final_sq
    first = move.build_sq_1 if isinstance(move, (DemeterMove, HephaestusMove)) else move.build_sq
    out.append((temp.position_to_text(), 1, 625 + first,
                _context(move.final_sq, move.from_sq, previous, prebuilt)))
    if god in (God.DEMETER, God.HEPHAESTUS, God.ATLAS):
        second = 25
        if isinstance(move, (DemeterMove, HephaestusMove)) and move.build_sq_2 is not None:
            second = move.build_sq_2
        elif isinstance(move, AtlasMove) and move.dome:
            second = 26
        temp.blocks[first] += 1
        if second == 26 and temp.blocks[first] == 4:
            second = 25  # a "dome" on a block that is already one: the engine's pass
        out.append((temp.position_to_text(), 2, 650 + second,
                    _context(move.final_sq, move.from_sq, first, prebuilt)))
    assert not isinstance(move, HermesMove)
    return out


def game_rows(position, moves, winner, game_number, validation, *, normal_result):
    """ROW records of one replayed game; raises on any illegal or inconsistent move."""
    import contextlib
    import io
    from database.models import char_to_god
    from game.board import Board, MOVE_CLASSES

    board = Board(position)
    rows = []
    for ply, text in enumerate(moves):
        if board.check_state() != 0:
            raise ValueError(f"Move after the end at ply {ply}")
        god = board.gods[0 if board.turn == 1 else 1]
        move = MOVE_CLASSES[god].from_text(text)
        if not board.move_is_valid(move):
            raise ValueError(f"Illegal move at ply {ply}: {text}")
        value = int(board.turn == winner)
        for pos, phase, policy, ctx in turn_rows(board, move):
            if pos[51:53] != position[51:53]:
                raise AssertionError("God codes changed")
            rows.append((np.frombuffer(pos.encode(), dtype=np.uint8), split_key(pos).encode(),
                         phase, policy, value, game_number, validation, ctx))
        with contextlib.redirect_stdout(io.StringIO()):
            board.make_move(move)
    terminal = board.check_state()
    if (terminal or normal_result) and terminal != winner:
        raise ValueError("Recorded winner conflicts with the final board")
    for c in position[51:53]:
        char_to_god(c)
    return np.array(rows, dtype=ROW)


# The engine's view of each orientation: board squares, context squares and policy indices move
# together (as train_glub.SymmetryRows; the second walk is a move action like phase 0's).
BOARD_SOURCES = np.asarray(TRANSFORMS)
DESTINATIONS = np.argsort(BOARD_SOURCES, axis=1)
SQUARE_TARGETS = np.column_stack((DESTINATIONS, np.full(8, -1)))
MOVES = (25 * DESTINATIONS[:, :, None] + DESTINATIONS[:, None, :]).reshape(8, 625)
POLICY_TARGETS = np.column_stack((MOVES, 625 + DESTINATIONS, 650 + DESTINATIONS, np.tile([675, 676], (8, 1))))


def orient(rows, transform):
    out = rows.copy()
    cells = out["position"][:, :50].reshape(-1, 25, 2)
    cells[:] = cells[:, BOARD_SOURCES[transform]]
    for name in ("active_worker", "movement_origin", "previous_build"):
        out["turn_context"][name] = SQUARE_TARGETS[transform, out["turn_context"][name]]
    out["policy"] = POLICY_TARGETS[transform, out["policy"]]
    return out
