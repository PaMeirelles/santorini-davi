// Exact depth-limited solver, independent of the MCTS code (Hope solver cross-check).
// Build: g++ -std=c++20 -O2 -Iengine/src engine/tools/prove.cpp engine/src/board.cpp engine/src/moves.cpp -o prove.exe
// Reads lines "<position> <turns>" and, for every complete turn of the side to move, prints
// "<text> <result>": W = forced win, L = forced loss within <turns> further turn changes,
// ? = not decided at that depth.
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "board.h"
#include "move_text.h"

using namespace Santorini;

// Result for the side to move: +1 win, -1 loss, 0 unknown. turns_left = turn changes allowed.
static int solve(const Board& board, int turns_left) {
    const int mover = board.get_turn();
    const auto legal = board.generate_legal_actions();
    if (legal.empty()) return -1;
    bool all_lost = true;
    for (int action : legal) {
        Board next = board;
        next.make_action(action);
        int r;
        if (next.get_won()) {
            r = next.get_turn() == mover ? 1 : -1;
        } else if (next.get_turn() == mover) {
            r = solve(next, turns_left);
        } else {
            r = turns_left == 0 ? 0 : -solve(next, turns_left - 1);
        }
        if (r > 0) return 1;
        if (r == 0) all_lost = false;
    }
    return all_lost ? -1 : 0;
}

static void turns(const Board& board, int mover, std::vector<int>& seq, const Board& root, int depth) {
    if (board.get_won() || board.get_turn() != mover) {
        int r;
        if (board.get_won()) r = board.get_turn() == mover ? 1 : -1;
        else r = -solve(board, depth);
        std::cout << sequence_to_text(seq, root) << " " << (r > 0 ? "W" : r < 0 ? "L" : "?") << "\n";
        return;
    }
    const auto legal = board.generate_legal_actions();
    if (legal.empty()) {
        std::cout << sequence_to_text(seq, root) << " L\n";
        return;
    }
    for (int action : legal) {
        Board next = board;
        next.make_action(action);
        seq.push_back(action);
        turns(next, mover, seq, root, depth);
        seq.pop_back();
    }
}

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string pos;
        int depth = 2;
        if (!(ss >> pos)) continue;
        ss >> depth;
        Board board(pos);
        std::vector<int> seq;
        std::cout << "POS " << pos << " depth " << depth << "\n";
        turns(board, board.get_turn(), seq, board, depth);
        std::cout.flush();
    }
}
