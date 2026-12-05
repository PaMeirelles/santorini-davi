#pragma once

#include <string>
#include <utility>
#include <vector>

#include "board.h"
#include "moves.h"

namespace Santorini {

inline std::string sq_to_text(int sq) {
    if (sq < 0 || sq > 24) return "";
    char r = 'a' + (sq % 5);
    char c = '1' + (sq / 5);
    return std::string({r, c});
}

// The mediator's text for one turn's action sequence, played from original_board.
inline std::string sequence_to_text(const std::vector<int>& seq, const Board& original_board) {
    if (seq.empty()) return "none";

    int from_sq = -1, to_sq = -1, build1 = -1, build2 = -1;
    bool dome = false;
    std::vector<std::pair<int, int>> walks;

    for (int act : seq) {
        if (act >= Board::MOVE_OFFSET && act < Board::BUILD_1_OFFSET) {
            from_sq = act / 25;
            to_sq = act % 25;
            walks.emplace_back(from_sq, to_sq);
        } else if (act >= Board::BUILD_1_OFFSET && act < Board::BUILD_2_OFFSET) {
            build1 = act - Board::BUILD_1_OFFSET;
        } else if (act >= Board::BUILD_2_OFFSET && act <= 674) {
            build2 = act - Board::BUILD_2_OFFSET;
        } else if (act == Board::DOME_ACTION) {
            dome = true;
        }
    }

    if (from_sq == -1 || to_sq == -1) return "none";

    Constants::God god = original_board.get_current_god();
    if (god == Constants::God::HERMES) {
        // Destinations only: "f t b", or "f1 t1 f2 t2 b" when both workers moved.
        if (build1 == -1) return "none";
        std::string res;
        for (const auto& [f, t] : walks) {
            if (f != t) res += sq_to_text(f) + sq_to_text(t);
        }
        if (res.empty()) res = sq_to_text(walks[0].first) + sq_to_text(walks[0].first);
        return res + sq_to_text(build1);
    }
    if (god == Constants::God::OLD_HERMES) {
        if (build1 == -1) return "none";
        return Moves::Move(from_sq, to_sq, build1, god).to_text(original_board);
    }
    if (god == Constants::God::ARTEMIS) {
        return Moves::Move(from_sq, to_sq, build1 == -1 ? from_sq : build1, god).to_text(original_board);
    }
    std::string res = sq_to_text(from_sq);
    res += sq_to_text(to_sq);
    if (build1 != -1) {
        res += sq_to_text(build1);
    }
    else {
        res += sq_to_text(from_sq);
    }

    // Append God specific extra build components
    if (god == Constants::God::PROMETHEUS && build2 != -1) {
        res += sq_to_text(build2);
    } else if (god == Constants::God::DEMETER && build2 != -1) {
        res += sq_to_text(build2);
    } else if (god == Constants::God::HEPHAESTUS && build2 != -1) {
        res += sq_to_text(build2);
    } else if (god == Constants::God::ATLAS && dome) {
        res += "D";
    }

    return res;
}

} // namespace Santorini
