#pragma once
// Gala (Davi 12 contender on Mirage 11.1.0): Paladini 23 Swing's clock on Davi. The budget for a
// move is the remaining clock divided by the expected number of own moves still to play, from the
// two gods and the board's height sum. Mirage spends remaining/10 on every move and ends its games
// with about 28% of the clock unused.
//
// Unlike Deep, Davi has no 1.5x next-depth gate: MCTS runs to its deadline, so a normal move spends
// its whole budget. Swing's scale 140 was set for Deep, whose normal moves spend ~0.81 of theirs;
// the same real spend here is scale 110 (140 x 0.81 ~ 113).
//
// The same rule serves the clock (ms) and the node clock (go gnodes/bnodes, in evaluations).
// setoption name swing_on value 0 gives Mirage's remaining/10 exactly.
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>
#include "board.h"
#include "swing_table.h"
#include "swing_table_mirage.h"

#ifndef GALA_TABLE
#define GALA_TABLE 0   // 0: Paladini 23.0.0 Swing table (Gala 12.0.0); 1: Mirage-game table (Gala 12.1.0)
#endif
#ifndef GALA_SCALE
#define GALA_SCALE 110
#endif
#ifndef GALA_TAIL
#define GALA_TAIL 30
#endif

namespace Santorini {

struct SwingParams {
    bool on = true;              // false: Mirage's remaining / 10
    int table = GALA_TABLE;      // 0 Swing's Paladini table, 1 the Mirage-game table
    int scale = GALA_SCALE;      // percent: budget = usable * scale / 100 / moves
    int tail = GALA_TAIL;        // tenths of an own move taken off the expected count (cheap last moves)
    int cap = 25;                // percent of the remaining clock, at most
    int reserve = 40;            // ms kept per expected own move for mediator overhead (clock only)
    int min_moves = 20;          // tenths: the divisor never goes below this
    bool forced = true;          // play at once when exactly one turn does not allow an immediate win
};
inline SwingParams SWING;

inline int swing_god(Constants::God g) {
    using Constants::God;
    switch (g) {
        case God::OLD_APOLLO: case God::APOLLO: return 0;
        case God::ARTEMIS: return 1;
        case God::ATHENA: return 2;
        case God::ATLAS: return 3;
        case God::DEMETER: return 4;
        case God::HEPHAESTUS: return 5;
        case God::OLD_HERMES: case God::HERMES: return 6;
        case God::MINOTAUR: return 7;
        case God::PAN: return 8;
        case God::PROMETHEUS: return 9;
    }
    return 3;
}

// Expected own moves to play, this one included, in tenths.
inline int swing_moves_tenths(const Board& board) {
    int h = 0;
    for (auto b : board.get_blocks()) h += std::min<int>(b, 4);
    const auto& gods = board.get_gods();
    const bool gray = board.get_turn() == 1;
    const int me = swing_god(gods[gray ? 0 : 1]), op = swing_god(gods[gray ? 1 : 0]);
    const int bin = std::min(h / 2, 40);
    const int moves = SWING.table == 1 ? SWING_MOVES_MIRAGE[me][op][bin] : SWING_MOVES[me][op][bin];
    return std::max(moves - SWING.tail, SWING.min_moves);
}

// Hard budget for this move, in the clock's units (ms, or nodes when in_nodes).
inline std::int64_t swing_budget(std::int64_t remaining, const Board& board, bool in_nodes) {
    if (!SWING.on) return remaining / 10;
    const int e10 = swing_moves_tenths(board);
    std::int64_t usable = remaining;
    if (!in_nodes) usable -= std::int64_t{SWING.reserve} * e10 / 10;
    usable = std::max(usable, remaining / 4);
    std::int64_t t = usable * SWING.scale * 10 / (100 * std::int64_t{e10});
    t = std::min(t, remaining * SWING.cap / 100);
    return std::max<std::int64_t>(t, 1);
}

namespace swing_detail {

// Whether the side to move can win within its turn (climb, or leave the opponent no action).
inline bool can_win_this_turn(const Board& board, int mover) {
    for (int action : board.generate_legal_actions()) {
        Board next = board;
        next.make_action(action);
        if (next.get_won() ? next.get_turn() == mover
                           : next.get_turn() != mover && next.generate_legal_actions().empty())
            return true;
        if (!next.get_won() && next.get_turn() == mover && can_win_this_turn(next, mover)) return true;
    }
    return false;
}

// Walks every complete turn of `mover`. Returns false to stop early (a win, or a second safe turn).
inline bool walk_turns(const Board& board, int mover, std::vector<int>& path,
                       std::unordered_set<std::string>& safe_positions, std::vector<int>& safe_path) {
    for (int action : board.generate_legal_actions()) {
        Board next = board;
        next.make_action(action);
        path.push_back(action);
        bool go_on = true;
        if (next.get_won()) {
            go_on = false;   // a turn that wins or loses outright: leave it to the search
        } else if (next.get_turn() == mover) {
            go_on = walk_turns(next, mover, path, safe_positions, safe_path);
        } else if (next.generate_legal_actions().empty()) {
            go_on = false;   // the opponent is left with no action: a win
        } else if (!can_win_this_turn(next, next.get_turn())) {
            if (safe_positions.insert(next.to_text()).second) {
                if (safe_positions.size() > 1) go_on = false;
                else safe_path = path;
            }
        }
        path.pop_back();
        if (!go_on) return false;
    }
    return true;
}

} // namespace swing_detail

// The action sequence of the one turn after which the opponent cannot win at once, if exactly one
// resulting position is safe and no turn wins. Every other turn loses at the opponent's next turn,
// so the search would play this turn anyway: playing it at once only saves the clock.
inline std::optional<std::vector<int>> swing_forced_turn(const Board& board) {
    std::vector<int> path, safe_path;
    std::unordered_set<std::string> safe_positions;
    if (!swing_detail::walk_turns(board, board.get_turn(), path, safe_positions, safe_path)) return std::nullopt;
    if (safe_positions.size() != 1) return std::nullopt;
    return safe_path;
}

inline bool set_swing_param(const std::string& name, double value) {
    const int v = static_cast<int>(value + (value < 0 ? -0.5 : 0.5));
    if (name == "swing_on") SWING.on = v != 0;
    else if (name == "swing_table") SWING.table = v;
    else if (name == "swing_scale") SWING.scale = v;
    else if (name == "swing_tail") SWING.tail = v;
    else if (name == "swing_cap") SWING.cap = v;
    else if (name == "swing_reserve") SWING.reserve = v;
    else if (name == "swing_min_moves") SWING.min_moves = v;
    else if (name == "swing_forced") SWING.forced = v != 0;
    else return false;
    return true;
}

} // namespace Santorini
