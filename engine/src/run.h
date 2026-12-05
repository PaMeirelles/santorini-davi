#pragma once

#include <iostream>
#include <string>
#include <sstream>
#include <optional>
#include <vector>
#include <algorithm>

#include "board.h"
#include "moves.h"
#include "search.h"
#include "move_text.h"

namespace Santorini {

class SantoriniEngine {
    size_t batch_size;

public:
    explicit SantoriniEngine(size_t batch_size = DEFAULT_MCTS_BATCH_SIZE) : batch_size(batch_size) {}

    std::string translate_sequence(const std::vector<int>& seq, const Board& original_board) const {
        return sequence_to_text(seq, original_board);
    }

    void run() {
        std::string line;
        while (std::getline(std::cin, line)) {
            std::stringstream ss(line);
            std::string command;
            ss >> command;

            if (command == "isready") {
                std::cout << "readyok" << std::endl;
            } else if (command == "position") {
                std::string position_str;
                if (std::getline(ss, position_str)) {
                    position_str.erase(0, position_str.find_first_not_of(" \t\n\r"));
                    try {
                        board.emplace(position_str);
                        std::cout << "Position set." << std::endl;
                    } catch (const std::exception& e) {
                        std::cerr << "Error setting position: " << e.what() << std::endl;
                    }
                } else {
                    std::cerr << "Error: Missing position argument." << std::endl;
                }
            } else if (command == "go") {
                if (!board) {
                    std::cout << "bestmove none" << std::endl;
                    continue;
                }

                int gtime = 1000;
                int btime = 1000;
                bool output_score = false;
                bool output_nodes = false;
                bool output_reused = false;
                std::optional<int> depth_opt = std::nullopt;

                std::string token;
                while (ss >> token) {
                    if (token == "gtime") {
                        ss >> gtime;
                    } else if (token == "btime") {
                        ss >> btime;
                    } else if (token == "score") {
                        output_score = true;
                    } else if (token == "nodes") {
                        output_nodes = true;
                    } else if (token == "reused") {
                        output_reused = true;
                    } else if (token == "depth" || token == "maxnodes") {  // maxnodes: mediator node matches; Davi counts evaluated nodes
                        int d;
                        if (ss >> d) {
                            depth_opt = d;
                        }
                    }
                }

                int remaining_time_ms = 1000 * 60 * 60; // 1 hour
                if (!depth_opt.has_value()) {
                    remaining_time_ms = (board->get_turn() == 1) ? gtime : btime;
                }

                SearchResult result = get_best_move(*board, remaining_time_ms, depth_opt, batch_size, &tree);

                if (output_score) {
                    std::cout << "info score " << result.score << std::endl;
                }
                if (output_nodes) {
                    std::cout << "info nodes " << result.nodes << std::endl;
                }
                if (output_reused) {
                    std::cout << "info reused " << result.reused << std::endl;
                }

                std::string bestmove_str = translate_sequence(result.best_action_sequence, *board);
                std::cout << "bestmove " << bestmove_str << std::endl;

            } else if (command == "setoption") {
                // setoption name <cpuct|fpu_value|fpu_relative|fpu_reduction|solver|win_check|reuse> value <v>
                std::string word, name, value;
                ss >> word >> name >> word >> value;
                SearchParams& sp = search_params();
                try {
                    if (name == "cpuct") sp.cpuct = std::stod(value);
                    else if (name == "fpu_value") sp.fpu_value = std::stod(value);
                    else if (name == "fpu_relative") sp.fpu_relative = std::stoi(value) != 0;
                    else if (name == "fpu_reduction") sp.fpu_reduction = std::stod(value);
                    else if (name == "solver") sp.solver = std::stoi(value) != 0;
                    else if (name == "win_check") sp.win_check = std::stoi(value) != 0;
                    else if (name == "reuse") {
                        sp.reuse = std::stoi(value) != 0;
                        if (!sp.reuse) tree.clear();
                    }
                    else std::cerr << "Unknown option: " << name << std::endl;
                } catch (const std::exception&) {
                    std::cerr << "Bad value for " << name << ": " << value << std::endl;
                }
            } else if (command == "newgame") {
                tree.clear();
            } else if (command == "quit") {
                break;
            } else if (!command.empty()) {
                std::cerr << "Unknown command: " << command << std::endl;
            }
        }
    }

private:
    std::optional<Board> board;
    SearchTree tree;
};

} // namespace Santorini