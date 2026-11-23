from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from context import ENGINE_SRC, canonical_key
from game.board import Board
from game.move import ApolloMove, HermesMove, MinotaurMove


ENUMERATE_TURNS = r'''#include <iostream>
#include "board.h"
#include "moves.h"

int main(int argc, char** argv) {
    const Santorini::Board root(argv[1]);
    for (int move : root.generate_legal_actions()) {
        Santorini::Board next = root;
        next.make_action(move);
        const auto builds = next.generate_legal_actions();
        if (builds.empty() || !next._sanity_check_workers()) return 2;
        for (int build : builds) {
            const Santorini::Moves::Move turn(move / 25, move % 25,
                build - Santorini::Board::BUILD_1_OFFSET, root.get_current_god());
            std::cout << turn.to_text(root) << '\n';
        }
    }
}
'''


def position(god, gray, blue, heights=None, *, side=0, athena=False, background=0):
    occupants = {**dict.fromkeys(gray, 'G'), **dict.fromkeys(blue, 'B')}
    heights = heights or {}
    return ''.join(f'{heights.get(i, background)}{occupants.get(i, "N")}'
                   for i in range(25)) + f'{side}{god}{god}{int(athena)}'


class LegalityMaskTests(unittest.TestCase):
    def test_runtime_turn_masks_and_serialization_match_mediator(self):
        cases = [
            (position(0, (6, 24), (7, 23)), ApolloMove,
             [ApolloMove(6, 5, 6), ApolloMove(6, 7, 8)], [ApolloMove(6, 7, 6)]),
            (position(0, (6, 24), (7, 23), dict.fromkeys((1, 2, 3, 8, 11, 12, 13), 4)),
             ApolloMove, [], [ApolloMove(6, 7, 6)]),
            (position(7, (6, 23), (7, 19)), MinotaurMove,
             [MinotaurMove(6, 11, 16), MinotaurMove(6, 7, 6)], [MinotaurMove(6, 7, 8)]),
            (position(7, (7, 19), (6, 23), {8: 4}, side=1), MinotaurMove,
             [MinotaurMove(6, 11, 16)], [MinotaurMove(6, 7, 6)]),
            (position(6, (6, 24), (20, 22), {6: 0, 7: 2, 20: 0, 22: 0, 24: 0},
                      background=4), HermesMove, [HermesMove(6, [], 7)], []),
            (position(6, (6, 24), (20, 22), dict.fromkeys((5, 6, 7, 8, 9, 13), 1) | {1: 2}),
             HermesMove, [HermesMove(6, [7, 8], 13), HermesMove(6, [1], 6),
                          HermesMove(6, [0], 6), HermesMove(6, [], 7)], []),
            (position(6, (20, 22), (6, 24), {6: 1, 7: 1, 8: 1, 1: 2}, side=1, athena=True),
             HermesMove, [HermesMove(6, [7, 8], 13), HermesMove(6, [], 1)],
             [HermesMove(6, [1], 6)]),
        ]
        self.assertEqual(len({canonical_key(case[0]) for case in cases}), len(cases))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'enumerate.cpp'
            executable = Path(directory) / 'enumerate.exe'
            source.write_text(ENUMERATE_TURNS)
            subprocess.run(['g++', '-std=c++17', '-O2', '-static', '-I', str(ENGINE_SRC),
                            str(source), str(ENGINE_SRC / 'board.cpp'),
                            str(ENGINE_SRC / 'moves.cpp'), '-o', str(executable)], check=True)
            for text, move_type, required, forbidden in cases:
                with self.subTest(position=text):
                    board = Board(text)
                    result = subprocess.check_output([str(executable), text], text=True).splitlines()
                    turns = set(result)
                    self.assertEqual(len(turns), len(result))
                    if move_type is not HermesMove:
                        workers = board.workers[:2] if board.turn == 1 else board.workers[2:]
                        expected = {
                            move.move_to_text()
                            for origin in workers
                            for target in range(25)
                            for build in range(25)
                            if board.move_is_valid(move := move_type(origin, target, build))
                        }
                        self.assertEqual(turns, expected)
                    else:
                        for turn in turns:
                            self.assertTrue(board.move_is_valid(move_type.from_text(turn)), turn)
                    for move in required:
                        self.assertIn(move.move_to_text(), turns)
                    for move in forbidden:
                        self.assertNotIn(move.move_to_text(), turns)
