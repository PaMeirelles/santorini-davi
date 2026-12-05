// Prints the engine's network input, to compare with training/newgods.py tensorize.
// Build (LibTorch headers, as build.cmd): see tools/encode_check.cmd.
// Each input line: "<position> <action> <action> ..." (one turn's actions). Per action prints
// one line of NN_INPUT_PLANES*25 characters '0'/'1': the input before that action, then plays it.
#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "board.h"
#include "evaluation.h"

using namespace Santorini;

int main() {
    std::string line;
    std::vector<float> buffer(NN_INPUT_PLANES * BOARD_PLANE_SIZE);
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream in(line);
        std::string position;
        in >> position;
        Board board(position);
        int action;
        while (in >> action) {
            std::fill(buffer.begin(), buffer.end(), 0.0f);
            encode_board(board, board.get_current_phase(), buffer.data());
            std::string out(buffer.size(), '0');
            for (size_t i = 0; i < buffer.size(); ++i) out[i] = buffer[i] != 0.0f ? '1' : '0';
            std::cout << out << "\n";
            const auto legal = board.generate_legal_actions();
            if (std::find(legal.begin(), legal.end(), action) == legal.end())
                std::cerr << "ILLEGAL " << action << " in " << line << std::endl;
            board.make_action(action);
        }
    }
    return 0;
}
