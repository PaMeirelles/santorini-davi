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
#include "swing_clock.h"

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
    // Tree reuse: keep the tree between searches and start the next one from the node of
    // the new position (found by comparing positions, up to two turns below the old root).
    // Off reproduces Hope 7.0.0.
    bool reuse = true;
};
inline SearchParams& search_params() {
    static SearchParams params;
    return params;
}

// What one search may spend. A tenth of time_ms is used unless a node or visit cap is given,
// or budget_ms (Gala's clock) says otherwise.
struct SearchLimits {
    int time_ms = 1000;
    std::optional<long> budget_ms;    // Gala: this move's time, from the remaining clock
    bool clock_managed = false;       // the budget came from a game clock (time or node clock)
    std::optional<long> max_nodes;    // new evaluations, inherited visits not counted
    std::optional<long> max_visits;   // root visits, inherited visits counted
};

// Visit statistics of one decision node, for policy targets. q is from the chooser's side
// (the side to move at the node); proven is +1 a proven win for that side, -1 a proven loss.
struct ChildStats {
    int action;
    int visits;
    double q;
    double prior;
    int proven;
    int proof_dist;
};
struct NodeStats {
    int phase;
    int visits;
    double q;
    int proven;
    int proof_dist;
    int best;
    std::vector<ChildStats> children;
};

struct SearchResult {
    std::vector<int> best_action_sequence;
    int score = 0;
    long nodes = 0;    // evaluations made by this search
    long reused = 0;   // visits the root inherited from the previous search
    bool win_check = false;  // the turn win check answered without searching
    // With record_visits: the root and every later decision of the same turn along the
    // chosen line, in order.
    std::vector<NodeStats> visit_path;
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

// The tree kept between searches. The root's position is the turn start `board` with
// `prefix` (the actions already chosen this turn) applied.
struct SearchTree {
    std::unique_ptr<MCTSNode> root;
    std::optional<Board> board;
    std::vector<int> prefix;
    void clear() { root.reset(); board.reset(); prefix.clear(); }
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

// The node of `target`'s position: a node where a turn starts, at most two turn changes
// below the root (our turn, then the opponent's). `board` is the position at `node`.
// `root_turn_start` says whether the root itself is a turn start (not a mid-turn root).
inline MCTSNode* find_position(MCTSNode* node, const Board& board, const std::string& target,
                               int target_phase, int turn_changes, bool root_turn_start = true) {
    if (board.get_won()) return nullptr;
    const bool turn_start = node->parent ? node->player_to_move != board.get_turn() : root_turn_start;
    if (turn_start && board.get_current_phase() == target_phase && board.to_text() == target) return node;
    if (!node->is_expanded) return nullptr;
    for (const auto& child : node->children) {
        Board next = board;
        next.make_action(child->action_idx);
        const int changes = turn_changes + (next.get_turn() != board.get_turn() ? 1 : 0);
        if (changes > 2) continue;
        if (MCTSNode* found = find_position(child.get(), next, target, target_phase, changes)) return found;
    }
    return nullptr;
}

inline MCTSNode* child_with_action(MCTSNode* node, int action) {
    if (!node || !node->is_expanded) return nullptr;
    for (const auto& child : node->children) {
        if (child->action_idx == action) return child.get();
    }
    return nullptr;
}

// Takes the subtree of the position `prefix` reaches from the turn start `turn_start` out of
// `tree` as a root for the side to move (`board` is that position), or returns null when the
// tree does not hold it.
inline std::unique_ptr<MCTSNode> take_subtree(SearchTree& tree, const Board& turn_start,
                                              const std::vector<int>& prefix, const Board& board) {
    if (!tree.root || !tree.board) return nullptr;
    MCTSNode* node = nullptr;
    size_t done = 0;
    const bool same_turn = !tree.prefix.empty() && prefix.size() >= tree.prefix.size() &&
        std::equal(tree.prefix.begin(), tree.prefix.end(), prefix.begin()) &&
        tree.board->get_current_phase() == turn_start.get_current_phase() &&
        tree.board->to_text() == turn_start.to_text();
    if (same_turn) {
        // A later decision of the root's own turn: walk down from the root.
        node = tree.root.get();
        done = tree.prefix.size();
    } else {
        Board root_board = *tree.board;
        for (int action : tree.prefix) root_board.make_action(action);
        node = find_position(tree.root.get(), root_board, turn_start.to_text(),
                             turn_start.get_current_phase(), 0, tree.prefix.empty());
    }
    for (; node && done < prefix.size(); ++done) node = child_with_action(node, prefix[done]);
    if (!node || !node->is_expanded) return nullptr;
    std::unique_ptr<MCTSNode> subtree;
    if (node == tree.root.get()) {
        subtree = std::move(tree.root);
    } else {
        for (auto& child : node->parent->children) {
            if (child.get() == node) subtree = std::move(child);
        }
    }
    tree.clear();  // frees the rest of the old tree
    // A node is stored for the side that chose it; a root is stored for the side to move.
    if (subtree->player_to_move != board.get_turn()) {
        subtree->player_to_move = board.get_turn();
        subtree->total_value = -subtree->total_value;
        if (subtree->proven) {
            // Proven for the chooser with a turn change before the children: for the side to
            // move the result flips and that turn change is not counted.
            subtree->proven = -subtree->proven;
            subtree->proof_dist -= 1;
        }
    }
    subtree->parent = nullptr;
    subtree->action_idx = -1;
    subtree->prior_prob = 1.0;
    return subtree;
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

namespace detail {

inline NodeStats node_stats(const MCTSNode& node, int phase) {
    NodeStats stats{phase, node.visits, node.get_q(), node.proven, node.proof_dist, -1, {}};
    stats.children.reserve(node.children.size());
    for (const auto& child : node.children) {
        stats.children.push_back({child->action_idx, child->visits, child->get_q(), child->prior_prob,
                                  child->proven, child->proof_dist});
    }
    if (const MCTSNode* best = final_child(&node)) stats.best = best->action_idx;
    return stats;
}

} // namespace detail

// Searches the position that `prefix` (the actions already chosen this turn, empty at a turn
// start) reaches from the turn start `turn_start`.
inline SearchResult get_best_move(
    const Board& turn_start,
    const std::vector<int>& prefix,
    const SearchLimits& limits,
    size_t batch_size = DEFAULT_MCTS_BATCH_SIZE,
    SearchTree* tree = nullptr,
    bool record_visits = false)
{
    using Clock = std::chrono::steady_clock;
    const auto end_time = Clock::now() + std::chrono::milliseconds(limits.budget_ms ? *limits.budget_ms
                                                                                    : limits.time_ms / 10);
    Board board = turn_start;
    for (int action : prefix) board.make_action(action);

    const SearchParams& sp = search_params();
    if (sp.win_check) {
        std::vector<int> path;
        std::vector<int> win;
        if (detail::find_turn_win(board, board.get_turn(), path, win)) {
            SearchResult result;
            result.win_check = true;
            result.best_action_sequence = win;
            Board after = board;
            for (int action : win) after.make_action(action);
            result.score = after.get_won() ? MATE : MATE - 1;
            if (record_visits) {
                // No search: each step lists only its winning action, proven, with no visits.
                const int dist = after.get_won() ? 0 : 1;
                Board step = board;
                for (int action : win) {
                    result.visit_path.push_back({step.get_current_phase(), 0, 1.0, 1, dist, action,
                                                 {{action, 0, 1.0, -1.0, 1, dist}}});
                    step.make_action(action);
                }
            }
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

    // Gala: a forced turn (the only one that leaves the opponent no immediate win) is played
    // without searching, so its clock goes to later moves.
    if (SWING.on && SWING.forced && limits.clock_managed && prefix.empty() && !record_visits) {
        if (auto forced = swing_forced_turn(board)) {
            SearchResult result;
            result.best_action_sequence = *forced;
            return result;
        }
    }

    std::unique_ptr<MCTSNode> root_owner;
    if (sp.reuse && tree) root_owner = detail::take_subtree(*tree, turn_start, prefix, board);
    const long reused_visits = root_owner ? root_owner->visits : 0;
    if (!root_owner) root_owner = std::make_unique<MCTSNode>(-1, nullptr, board.get_turn(), 1.0);
    MCTSNode& root = *root_owner;
    long nodes_searched = 0;
    bool tree_stuck = false;
    std::vector<detail::PendingLeaf> pending;
    pending.reserve(batch_size);
    std::vector<const Board*> batch_boards;
    batch_boards.reserve(batch_size);
    // Whether `queued` more evaluations stay under the node and visit caps.
    auto under_caps = [&](long queued) {
        return (!limits.max_nodes || nodes_searched + queued < *limits.max_nodes) &&
               (!limits.max_visits || root.visits + queued < *limits.max_visits);
    };

    while (!root.proven && !tree_stuck && Clock::now() < end_time && under_caps(0)) {
        pending.clear();
        // A subtree with every leaf queued is skipped until the batch returns.
        // Flush early when the tree, clock, or caps cannot fill the batch.
        while (pending.size() < batch_size && !root.is_batch_blocked() &&
               under_caps(static_cast<long>(pending.size())) && Clock::now() < end_time) {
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
    result.reused = reused_visits;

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
                if (record_visits) result.visit_path.push_back(detail::node_stats(*curr, temp_board.get_current_phase()));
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
    if (tree) {
        tree->clear();
        if (sp.reuse) {
            tree->root = std::move(root_owner);
            tree->board.emplace(turn_start);
            tree->prefix = prefix;
        }
    }
    return result;
}

} // namespace Santorini
