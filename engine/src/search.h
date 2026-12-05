#pragma once

#include <vector>
#include <memory>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#include "board.h"
#include "evaluation.h"

namespace Santorini {

using sq_i = int8_t;
constexpr int MATE = 10000;
constexpr int DEFAULT_MCTS_BATCH_SIZE = 16;

// Exploration settings, changeable with setoption. Defaults reproduce the untuned search:
// c_puct 1.4 and an unvisited child valued at 0 (fpu_value). With fpu_relative set, an
// unvisited child is valued at its parent's Q (from the chooser's side) minus fpu_reduction.
struct SearchParams {
    double cpuct = 1.4;
    double fpu_value = 0.0;
    bool fpu_relative = false;
    double fpu_reduction = 0.0;
};
inline SearchParams& search_params() {
    static SearchParams params;
    return params;
}

struct SearchResult {
    std::vector<int> best_action_sequence;
    int score = 0;
    long nodes = 0;
};

struct MCTSNode {
    int action_idx;
    MCTSNode* parent;
    std::vector<std::unique_ptr<MCTSNode>> children;

    int visits = 0;
    double total_value = 0.0;
    double prior_prob = 0.0;
    int player_to_move;
    bool is_expanded = false;
    int pending_visits = 0;
    int blocked_children = 0;

    MCTSNode(int action, MCTSNode* p, int ptm, double prob)
        : action_idx(action), parent(p), player_to_move(ptm), prior_prob(prob) {}

    double get_q() const {
        if (visits == 0) return 0.0;
        return total_value / visits;
    }

    bool is_batch_blocked() const {
        return is_expanded ? blocked_children == static_cast<int>(children.size()) : pending_visits > 0;
    }

    // Q is already from the action chooser's perspective. Each pending visit
    // temporarily contributes a value of -1 to encourage other selections.
    double get_puct_score() const {
        const SearchParams& sp = search_params();
        const double c_puct = sp.cpuct;
        const int effective_visits = visits + pending_visits;
        double q;
        if (effective_visits) {
            q = (total_value - pending_visits) / effective_visits;
        } else if (sp.fpu_relative) {
            // The parent's Q is stored from the side that chose the parent; flip it when
            // that side is not the one choosing among this node's siblings.
            const double parent_q = parent->get_q();
            q = (parent->player_to_move == player_to_move ? parent_q : -parent_q) - sp.fpu_reduction;
        } else {
            q = sp.fpu_value;
        }
        const int parent_visits = parent->visits + parent->pending_visits;
        const double u = c_puct * prior_prob * std::sqrt(parent_visits) / (1.0 + effective_visits);
        return q + u;
    }
};

namespace detail {

struct PendingLeaf {
    MCTSNode* node;
    Board board;
    std::vector<int> legal_actions;
};

inline void adjust_pending_visits(MCTSNode* node, int delta) {
    int child_blocked_delta = 0;
    for (; node; node = node->parent) {
        const bool was_blocked = node->is_batch_blocked();
        node->pending_visits += delta;
        node->blocked_children += child_blocked_delta;
        child_blocked_delta = static_cast<int>(node->is_batch_blocked()) - static_cast<int>(was_blocked);
    }
}

inline void backpropagate(MCTSNode* node, int leaf_player, double value) {
    for (; node; node = node->parent) {
        ++node->visits;
        node->total_value += node->player_to_move == leaf_player ? value : -value;
    }
}

inline void expand(PendingLeaf& leaf, const NNOutput& output) {
    double total_p = 0.0;
    for (int action : leaf.legal_actions) {
        total_p += output.policy_probs[action];
    }

    leaf.node->children.reserve(leaf.legal_actions.size());
    for (int action : leaf.legal_actions) {
        const double prior = total_p > 0 ? output.policy_probs[action] / total_p : 1.0 / leaf.legal_actions.size();
        leaf.node->children.push_back(std::make_unique<MCTSNode>(action, leaf.node, leaf.board.get_turn(), prior));
    }
    leaf.node->is_expanded = true;
}

} // namespace detail

inline SearchResult get_best_move(
    Board& board,
    int remaining_time_ms,
    std::optional<int> max_iterations_opt = std::nullopt,
    size_t batch_size = DEFAULT_MCTS_BATCH_SIZE)
{
    using Clock = std::chrono::steady_clock;
    const auto end_time = Clock::now() + std::chrono::milliseconds(remaining_time_ms / 10);

    MCTSNode root(-1, nullptr, board.get_turn(), 1.0);
    long nodes_searched = 0;
    std::vector<detail::PendingLeaf> pending;
    pending.reserve(batch_size);
    std::vector<const Board*> batch_boards;
    batch_boards.reserve(batch_size);

    while (Clock::now() < end_time && (!max_iterations_opt || nodes_searched < *max_iterations_opt)) {
        pending.clear();
        // A subtree with every leaf queued is skipped until the batch returns.
        // Flush early when the tree, clock, or iteration cap cannot fill the batch.
        while (pending.size() < batch_size && !root.is_batch_blocked() &&
               (!max_iterations_opt || nodes_searched + static_cast<long>(pending.size()) < *max_iterations_opt) &&
               Clock::now() < end_time) {
            MCTSNode* node = &root;
            Board sim_board = board;
            while (node->is_expanded) {
                MCTSNode* best_child = nullptr;
                double best_score = -std::numeric_limits<double>::infinity();
                for (const auto& child : node->children) {
                    if (child->is_batch_blocked()) continue;
                    const double score = child->get_puct_score();
                    if (score > best_score) {
                        best_score = score;
                        best_child = child.get();
                    }
                }
                node = best_child;
                sim_board.make_action(node->action_idx);
            }

            auto legal_actions = sim_board.generate_legal_actions();
            if (sim_board.get_won() || legal_actions.empty()) {
                detail::backpropagate(node, sim_board.get_turn(), sim_board.get_won() ? 1.0 : -1.0);
                ++nodes_searched;
                continue;
            }

            detail::adjust_pending_visits(node, 1);
            pending.push_back({node, std::move(sim_board), std::move(legal_actions)});
        }

        if (pending.empty()) continue;
        batch_boards.clear();
        for (const auto& leaf : pending) {
            batch_boards.push_back(&leaf.board);
        }
        const auto outputs = evaluate_boards_nn(batch_boards);
        for (size_t i = 0; i < pending.size(); ++i) {
            auto& leaf = pending[i];
            // Release the reservation while the node is still a leaf.
            detail::adjust_pending_visits(leaf.node, -1);
            detail::expand(leaf, outputs[i]);
            detail::backpropagate(leaf.node, leaf.board.get_turn(), outputs[i].value);
            ++nodes_searched;
        }
    }

    SearchResult result;
    result.nodes = nodes_searched;

    if (!root.children.empty()) {
        MCTSNode* root_best = nullptr;
        int max_visits = -1;
        for (const auto& child : root.children) {
            if (child->visits > max_visits) {
                max_visits = child->visits;
                root_best = child.get();
            }
        }
        if (root_best) {
            double q = root_best->get_q();
            if (root_best->player_to_move != root.player_to_move) {
                q = -q;
            }
            result.score = static_cast<int>(q * MATE);
        }

        // EXTRACT FULL TURN SEQUENCE (Principal Variation)
        MCTSNode* curr = &root;
        Board temp_board = board;
        int initial_turn = temp_board.get_turn();

        while (temp_board.get_turn() == initial_turn) {
            MCTSNode* best_child = nullptr;

            if (curr && curr->is_expanded && !curr->children.empty()) {
                int max_child_visits = -1;
                for (const auto& child : curr->children) {
                    if (child->visits > max_child_visits) {
                        max_child_visits = child->visits;
                        best_child = child.get();
                    }
                }
            }

            if (best_child) {
                result.best_action_sequence.push_back(best_child->action_idx);
                temp_board.make_action(best_child->action_idx);
                curr = best_child;
            } else {
                auto legal_actions = temp_board.generate_legal_actions();
                if (legal_actions.empty()) break;

                int fallback_action = legal_actions[0];
                result.best_action_sequence.push_back(fallback_action);
                temp_board.make_action(fallback_action);
                curr = nullptr;
            }
        }
    }
    return result;
}

} // namespace Santorini