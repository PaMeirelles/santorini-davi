#pragma once

#include <iostream>
#include <string>
#include <sstream>
#include <optional>
#include <vector>
#include <algorithm>
#include <iomanip>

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
                // position <text> [actions a1 a2 ...]: a turn start, then optionally the
                // actions (network indices) already chosen this turn.
                std::string position_str;
                if (ss >> position_str) {
                    try {
                        Board start(position_str);
                        Board current = start;
                        std::vector<int> actions;
                        std::string word;
                        if (ss >> word) {
                            if (word != "actions") throw std::invalid_argument("expected 'actions', got " + word);
                            int action;
                            while (ss >> action) {
                                const auto legal = current.generate_legal_actions();
                                if (current.get_won() || std::find(legal.begin(), legal.end(), action) == legal.end())
                                    throw std::invalid_argument("illegal action " + std::to_string(action));
                                current.make_action(action);
                                if (current.get_turn() != start.get_turn() || current.get_won())
                                    throw std::invalid_argument("actions end the turn");
                                actions.push_back(action);
                            }
                        }
                        board.emplace(start);
                        prefix = std::move(actions);
                        std::cout << "Position set." << std::endl;
                    } catch (const std::exception& e) {
                        std::cerr << "Error setting position: " << e.what() << std::endl;
                    }
                } else {
                    std::cerr << "Error: Missing position argument." << std::endl;
                }
            } else if (command == "positionstate") {
                // positionstate <text> <phase> <active> <origin> <previous_build> <prebuilt>: a
                // mid-turn root from a corpus row's turn context, the turn's earlier actions unknown.
                std::string position_str;
                int phase, active, origin, previous_build, prebuilt;
                if (ss >> position_str >> phase >> active >> origin >> previous_build >> prebuilt) {
                    try {
                        Board state(position_str);
                        state.set_turn_state(phase, active, origin, previous_build, prebuilt != 0);
                        if (state.generate_legal_actions().empty()) throw std::invalid_argument("no legal actions");
                        board.emplace(state);
                        prefix.clear();
                        tree.clear();
                        std::cout << "Position set." << std::endl;
                    } catch (const std::exception& e) {
                        std::cerr << "Error setting position: " << e.what() << std::endl;
                    }
                } else {
                    std::cerr << "Error: positionstate needs a position and five numbers." << std::endl;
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
                bool output_visits = false;
                SearchLimits limits;
                long long gnodes = -1, bnodes = -1;   // Gala node clock: evaluations left for the game
                bool output_total_nodes = false;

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
                    } else if (token == "visits") {
                        output_visits = true;
                    } else if (token == "totalnodes") {   // node clock: what the mediator charges
                        output_total_nodes = true;
                    } else if (token == "gnodes") {
                        ss >> gnodes;
                    } else if (token == "bnodes") {
                        ss >> bnodes;
                    } else if (token == "depth" || token == "maxnodes") {  // maxnodes: mediator node matches; Davi counts evaluated nodes
                        long d;
                        if (ss >> d) {
                            limits.max_nodes = d;
                        }
                    } else if (token == "maxvisits") {  // root visits, the ones inherited from the last search included
                        long v;
                        if (ss >> v) {
                            limits.max_visits = v;
                        }
                    }
                }

                if (!limits.max_nodes && !limits.max_visits && gnodes > 0 && bnodes > 0) {
                    limits.max_nodes = static_cast<long>(swing_budget(board->get_turn() == 1 ? gnodes : bnodes, *board, true));
                    limits.clock_managed = true;
                }
                limits.time_ms = 1000 * 60 * 60 * 10;  // an hour of search under a node or visit cap
                if (!limits.max_nodes && !limits.max_visits) {
                    limits.time_ms = (board->get_turn() == 1) ? gtime : btime;
                    limits.budget_ms = static_cast<long>(swing_budget(limits.time_ms, *board, false));
                    limits.clock_managed = true;
                }

                SearchResult result = get_best_move(*board, prefix, limits, batch_size, &tree, output_visits);

                if (output_score) {
                    std::cout << "info score " << result.score << std::endl;
                }
                if (output_nodes) {
                    std::cout << "info nodes " << result.nodes << std::endl;
                }
                if (output_total_nodes) {
                    std::cout << "info totalnodes " << result.nodes << std::endl;
                }
                if (output_reused) {
                    std::cout << "info reused " << result.reused << std::endl;
                }
                if (output_visits) {
                    print_visits(result);
                }

                // From a mid-turn root the move text covers the whole turn, prefix included.
                std::vector<int> turn = prefix;
                turn.insert(turn.end(), result.best_action_sequence.begin(), result.best_action_sequence.end());
                std::string bestmove_str = translate_sequence(turn, *board);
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
                    else if (set_swing_param(name, std::stod(value))) {}
                    else if (name == "reuse") {
                        sp.reuse = std::stoi(value) != 0;
                        if (!sp.reuse) tree.clear();
                    }
                    else std::cerr << "Unknown option: " << name << std::endl;
                } catch (const std::exception&) {
                    std::cerr << "Bad value for " << name << ": " << value << std::endl;
                }
            } else if (command == "turnactions") {
                // turnactions <move text>: the action sequence of that move from the current turn
                // start, and the position it leads to (or "won").
                std::string text;
                ss >> text;
                std::vector<int> path;
                std::vector<int> found;
                if (board && find_turn_text(*board, *board, text, path, found)) {
                    Board after = *board;
                    std::cout << "turnactions";
                    for (int action : found) {
                        std::cout << ' ' << action;
                        after.make_action(action);
                    }
                    std::cout << " next " << (after.get_won() ? std::string("won") : after.to_text()) << std::endl;
                } else {
                    std::cout << "turnactions none" << std::endl;
                }
            } else if (command == "turnfromactions") {
                // turnfromactions a1 a2 ...: apply actions from the current turn start until the
                // turn ends; "turnfromactions <used> next <position|won>", or "none" when an action
                // is illegal or the list ends mid-turn. For move texts turnactions cannot read.
                std::vector<int> actions;
                for (int a; ss >> a;) actions.push_back(a);
                bool ok = board.has_value();
                size_t used = 0;
                std::optional<Board> after = board;
                if (ok) {
                    const auto turn = after->get_turn();
                    while (used < actions.size() && !after->get_won() && after->get_turn() == turn) {
                        const auto legal = after->generate_legal_actions();
                        if (std::find(legal.begin(), legal.end(), actions[used]) == legal.end()) { ok = false; break; }
                        after->make_action(actions[used++]);
                    }
                    ok = ok && used > 0 && (after->get_won() || after->get_turn() != turn);
                }
                if (ok) std::cout << "turnfromactions " << used << " next "
                                  << (after->get_won() ? std::string("won") : after->to_text()) << std::endl;
                else std::cout << "turnfromactions none" << std::endl;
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
    std::vector<int> prefix;  // actions already chosen this turn from `board`
    SearchTree tree;

    // One line per decision: step, phase, visits, q and proof of the node, its chosen action,
    // then each child as action:visits:q:prior:proven:proof_dist. q is from the side to move.
    static void print_visits(const SearchResult& result) {
        std::ostringstream out;
        out.setf(std::ios::fixed);
        for (size_t step = 0; step < result.visit_path.size(); ++step) {
            const NodeStats& node = result.visit_path[step];
            out << "info visits step " << step << " phase " << node.phase << " n " << node.visits
                << std::setprecision(5) << " q " << node.q << " proven " << node.proven
                << " dist " << node.proof_dist << " best " << node.best
                << (result.win_check ? " source wincheck" : " source search") << " children";
            for (const ChildStats& child : node.children) {
                out << ' ' << child.action << ':' << child.visits << ':' << std::setprecision(5) << child.q
                    << ':' << std::setprecision(6) << child.prior << ':' << child.proven << ':' << child.proof_dist;
            }
            out << '\n';
        }
        out << "info pv";
        for (int action : result.best_action_sequence) out << ' ' << action;
        std::cout << out.str() << std::endl;
    }

    // The first action sequence from `board` to the end of `mover`'s turn whose move text is
    // `text`. Like the win check, a winning move still finishes the turn with its build.
    static bool find_turn_text(const Board& start, const Board& current, const std::string& text,
                               std::vector<int>& path, std::vector<int>& found) {
        const auto legal = current.generate_legal_actions();
        if (legal.empty() || current.get_turn() != start.get_turn()) {
            if (!path.empty() && sequence_to_text(path, start) == text) {
                found = path;
                return true;
            }
            return false;
        }
        for (int action : legal) {
            Board next = current;
            next.make_action(action);
            path.push_back(action);
            const bool hit = find_turn_text(start, next, text, path, found);
            path.pop_back();
            if (hit) return true;
        }
        return false;
    }
};

} // namespace Santorini