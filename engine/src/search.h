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
    // Hope: exact proofs. solver propagates proven wins/losses through the tree (MCTS-Solver)
    // and plays the shortest proven win; win_check plays a win available this turn without
    // searching. Both off reproduces Glub 6.3.0.
    bool solver = true;
    bool win_check = true;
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
    // Proven result for player_to_move (the side that chose this action): +1 win, -1 loss,
    // 0 unknown. proof_dist counts the turn changes between this action and the end.
    int proven = 0;
    int proof_dist = 0;

    MCTSNode(int action, MCTSNode* p, int ptm, double prob)
        : action_idx(action), parent(p), player_to_move(ptm), prior_prob(prob) {}

    double get_q() const {
        if (visits == 0) return 0.0;
        return total_value / visits;
    }

    // A proven node is never selected again, so it counts as blocked.
    bool is_batch_blocked() const {
        if (proven) return true;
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

// Marks a node proven and keeps the ancestors' blocked_children counts in step.
inline void mark_proven(MCTSNode* node, int outcome, int dist) {
    const bool was_blocked = node->is_batch_blocked();
    node->proven = outcome;
    node->proof_dist = dist;
    int delta = was_blocked ? 0 : 1;
    for (MCTSNode* p = node->parent; p && delta; p = p->parent) {
        const bool p_was_blocked = p->is_batch_blocked();
        p->blocked_children += delta;
        delta = static_cast<int>(p->is_batch_blocked()) - static_cast<int>(p_was_blocked);
    }
}

// After `node` is proven, prove its ancestors where the children settle the result: any
// child winning for the side to move wins the position, all children losing loses it.
inline void propagate_proofs(MCTSNode* node) {
    for (MCTSNode* p = node->parent; p && !p->proven; p = p->parent) {
        const int chooser = p->children.front()->player_to_move;
        int best_win = std::numeric_limits<int>::max();
        int longest_loss = -1;
        bool all_lost = true;
        for (const auto& child : p->children) {
            if (child->proven > 0) {
                best_win = std::min(best_win, child->proof_dist);
            } else if (child->proven < 0) {
                longest_loss = std::max(longest_loss, child->proof_dist);
            } else {
                all_lost = false;
            }
        }
        int outcome;
        int dist;
        if (best_win != std::numeric_limits<int>::max()) {
            outcome = 1;
            dist = best_win;
        } else if (all_lost) {
            outcome = -1;
            dist = longest_loss;
        } else {
            return;
        }
        const bool turn_change = p->player_to_move != chooser;
        mark_proven(p, turn_change ? -outcome : outcome, dist + (turn_change ? 1 : 0));
    }
}

// The child to play: the shortest proven win, else the most visited child not proven lost,
// else (everything lost) the longest proven loss.
inline MCTSNode* final_child(const MCTSNode* node) {
    MCTSNode* best = nullptr;
    auto better = [&](const MCTSNode* c) {
        if (!best) return true;
        const int rank_c = c->proven > 0 ? 2 : c->proven == 0 ? 1 : 0;
        const int rank_b = best->proven > 0 ? 2 : best->proven == 0 ? 1 : 0;
        if (rank_c != rank_b) return rank_c > rank_b;
        if (rank_c == 2 && c->proof_dist != best->proof_dist) return c->proof_dist < best->proof_dist;
        if (rank_c == 0 && c->proof_dist != best->proof_dist) return c->proof_dist > best->proof_dist;
        return c->visits > best->visits;
    };
    for (const auto& child : node->children) {
        if (better(child.get())) best = child.get();
    }
    return best;
}

// Shortest action sequence that wins within the side to move's current turn, by climbing
// or by leaving the opponent no legal action. Search depth is bounded by the turn.
inline bool find_turn_win(const Board& board, int mover, std::vector<int>& path, std::vector<int>& best) {
    if (!best.empty() && path.size() + 1 >= best.size()) return false;
    for (int action : board.generate_legal_actions()) {
        Board next = board;
        next.make_action(action);
        path.push_back(action);
        const bool won = next.get_won()
            ? next.get_turn() == mover
            : next.get_turn() != mover && next.generate_legal_actions().empty();
        if (won) {
            best = path;
        } else if (!next.get_won() && next.get_turn() == mover) {
            find_turn_win(next, mover, path, best);
        }
        path.pop_back();
        if (best.size() == 1) return true;
    }
    return !best.empty();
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

    const SearchParams& sp = search_params();
    if (sp.win_check) {
        std::vector<int> path;
        std::vector<int> win;
        if (detail::find_turn_win(board, board.get_turn(), path, win)) {
            SearchResult result;
            result.best_action_sequence = win;
            Board after = board;
            for (int action : win) after.make_action(action);
            result.score = after.get_won() ? MATE : MATE - 1;
            // Like the PV below: finish the turn after a winning move, whose text still
            // carries a build.
            while (after.get_turn() == board.get_turn()) {
                const auto legal = after.generate_legal_actions();
                if (legal.empty()) break;
                result.best_action_sequence.push_back(legal[0]);
                after.make_action(legal[0]);
            }
            return result;
        }
    }

    MCTSNode root(-1, nullptr, board.get_turn(), 1.0);
    long nodes_searched = 0;
    bool tree_stuck = false;
    std::vector<detail::PendingLeaf> pending;
    pending.reserve(batch_size);
    std::vector<const Board*> batch_boards;
    batch_boards.reserve(batch_size);

    while (!root.proven && !tree_stuck && Clock::now() < end_time &&
           (!max_iterations_opt || nodes_searched < *max_iterations_opt)) {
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
                if (!best_child) break;  // cannot happen while the root is unblocked
                node = best_child;
                sim_board.make_action(node->action_idx);
            }
            if (node->is_expanded) {
                tree_stuck = pending.empty();
                break;
            }

            auto legal_actions = sim_board.generate_legal_actions();
            if (sim_board.get_won() || legal_actions.empty()) {
                const double v = sim_board.get_won() ? 1.0 : -1.0;
                detail::backpropagate(node, sim_board.get_turn(), v);
                ++nodes_searched;
                if (sp.solver && node != &root) {
                    const bool same_side = node->player_to_move == sim_board.get_turn();
                    detail::mark_proven(node, same_side ? static_cast<int>(v) : -static_cast<int>(v), same_side ? 0 : 1);
                    detail::propagate_proofs(node);
                }
                continue;
            }

            detail::adjust_pending_visits(node, 1);
            pending.push_back({node, std::move(sim_board), std::move(legal_actions)});
        }

        if (pending.empty()) continue;  // also when a proof just ended the search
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
        MCTSNode* root_best = detail::final_child(&root);
        if (root.proven) {
            result.score = root.proven * (MATE - root.proof_dist);
        } else if (root_best) {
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
                best_child = detail::final_child(curr);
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