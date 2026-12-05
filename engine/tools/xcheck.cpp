// Rules cross-check against the mediator (no LibTorch needed).
// Build: g++ -std=c++20 -O2 -Iengine/src engine/tools/xcheck.cpp engine/src/board.cpp engine/src/moves.cpp -o xcheck.exe
// Then, from the mediator: python -m game.xcheck_engine xcheck.exe 3000 7 dups-ok
// Reads positions (one per line). Per position prints "POS <position> <any action 0/1>", then
// "MOVE <text> <position after> 0" for every complete action sequence of the turn. Different
// sequences can reach the same position (Hermes walking A then B, or B then A).
#include <iostream>
#include <string>
#include <vector>
#include "board.h"
#include "move_text.h"

using namespace Santorini;

static void turns(const Board& board, int turn, std::vector<int>& seq, const Board& root) {
    if (board.get_turn() != turn) {
        std::cout << "MOVE " << sequence_to_text(seq, root) << " " << board.to_text() << " 0\n";
        return;
    }
    for (int action : board.generate_legal_actions()) {
        Board next = board;
        next.make_action(action);
        seq.push_back(action);
        turns(next, turn, seq, root);
        seq.pop_back();
    }
}

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line.back() == '\r') line.pop_back();
        Board board(line);
        std::cout << "POS " << board.to_text() << " " << (board.generate_legal_actions().empty() ? 0 : 1) << "\n";
        std::vector<int> seq;
        turns(board, board.get_turn(), seq, board);
    }
    return 0;
}
