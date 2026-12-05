#pragma once

#include <vector>
#include <array>
#include <iostream>
#include <filesystem>
#include <algorithm>
#include <torch/script.h>
#include "board.h"
#include "context_planes.h"
#include "constants.h"

#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace Santorini {

    namespace fs = std::filesystem;

    inline fs::path get_executable_dir() {
#ifdef _WIN32
        char path[MAX_PATH];
        GetModuleFileNameA(NULL, path, MAX_PATH);
        return fs::path(path).parent_path();
#else
        return fs::read_symlink("/proc/self/exe").parent_path();
#endif
    }

    inline torch::jit::script::Module& get_evaluator_model() {
        static torch::jit::script::Module module;
        static bool is_loaded = false;

        if (!is_loaded) {
            try {
                fs::path model_path = get_executable_dir() / "santorini_evaluator.pt";

                if (!fs::exists(model_path)) {
                    std::cerr << "[ERROR] Model file not found at: " << model_path.string() << "\n";
                    std::exit(-1);
                }

                module = torch::jit::load(model_path.string());
                module.to(torch::kCUDA);
                module.eval();
                is_loaded = true;

            } catch (const c10::Error& e) {
                std::cerr << "LibTorch error: " << e.msg() << "\n";
                std::exit(-1);
            }
        }
        return module;
    }

    struct NNOutput {
        float value;
        std::array<float, Board::TOTAL_ACTIONS> policy_probs;
    };

    // Planes 0..35 as before; 36..39 are the new gods (36 my Apollo, 37 my Hermes, 38 the
    // opponent's Apollo, 39 the opponent's Hermes). The 10-way god planes 8..27 cover the
    // original gods 0..9, Old Apollo and Old Hermes included; they stay empty for a new god.
    constexpr int NN_INPUT_PLANES = 40;
    constexpr int NN_NEW_GOD_PLANES = 36;

    // -1 for the new gods, which have planes of their own (nn_new_god_plane).
    constexpr int nn_god_index(Constants::God god) {
        if (god == Constants::God::APOLLO || god == Constants::God::HERMES) return -1;
        return static_cast<int>(god);
    }
    constexpr int nn_new_god_plane(Constants::God god) {
        return god == Constants::God::APOLLO ? 0 : god == Constants::God::HERMES ? 1 : -1;
    }
    constexpr int BOARD_PLANE_SIZE = 25;

    // The destination is one zeroed row of the batch. Each board supplies its own context.
    inline void encode_board(const Board& b, int phase_idx, float* dst) {
        auto at = [dst](int plane, int r, int c) -> float& {
            return dst[plane * BOARD_PLANE_SIZE + r * 5 + c];
        };

        auto blocks = b.get_blocks();
        for (int i = 0; i < 25; ++i) {
            int h = blocks[i];
            if (h >= 1 && h <= 4) {
                at(h - 1, i / 5, i % 5) = 1.0f;
            }
        }

        int my_god_idx, opp_god_idx;
        std::array<int, 2> my_workers, opp_workers;
        float is_player_1 = (b.get_turn() == 1) ? 1.0f : 0.0f;

        auto workers = b.get_workers();
        auto gods = b.get_gods();

        if (b.get_turn() == 1) {
            my_workers = {workers[0], workers[1]};
            opp_workers = {workers[2], workers[3]};
            my_god_idx = nn_god_index(gods[0]);
            opp_god_idx = nn_god_index(gods[1]);
        } else {
            my_workers = {workers[2], workers[3]};
            opp_workers = {workers[0], workers[1]};
            my_god_idx = nn_god_index(gods[1]);
            opp_god_idx = nn_god_index(gods[0]);
        }

        for (int idx : my_workers) at(4, idx / 5, idx % 5) = 1.0f;
        for (int idx : opp_workers) at(5, idx / 5, idx % 5) = 1.0f;

        bool athena_active = b.get_prevent_up_next_turn();
        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 5; ++c) {
                at(6, r, c) = is_player_1;
                if (athena_active) at(7, r, c) = 1.0f;
            }
        }

        const int my_plane = my_god_idx >= 0 ? 8 + my_god_idx
            : NN_NEW_GOD_PLANES + nn_new_god_plane(gods[b.get_turn() == 1 ? 0 : 1]);
        const int opp_plane = opp_god_idx >= 0 ? 18 + opp_god_idx
            : NN_NEW_GOD_PLANES + 2 + nn_new_god_plane(gods[b.get_turn() == 1 ? 1 : 0]);
        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 5; ++c) {
                at(my_plane, r, c) = 1.0f;
                at(opp_plane, r, c) = 1.0f;
            }
        }

        // Hermes' second walk is shown as the move phase with the first walk as context (active
        // worker where it ended, movement origin where it began), which no other move phase has.
        // After the power either worker builds, so the build phase has no active worker.
        const bool hermes_second = phase_idx == Board::HERMES_SECOND_PHASE;
        const bool power_build = phase_idx == 1 && b.get_hermes_power();
        const int phase_plane = phase_idx == Board::PRE_MOVE_PHASE ? 35 : hermes_second ? 28 : 28 + phase_idx;
        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 5; ++c) {
                at(phase_plane, r, c) = 1.0f;
            }
        }

        encode_context_planes(dst + 31 * BOARD_PLANE_SIZE,
                              power_build ? -1 : b.get_active_worker(),
                              power_build ? -1 : b.get_movement_origin(),
                              b.get_previous_build(), b.get_prometheus_prebuilt());
    }

    inline torch::Tensor evaluator_input(size_t count) {
        const auto n = static_cast<int64_t>(count);
        static torch::Tensor cpu_buffer;
        if (!cpu_buffer.defined() || cpu_buffer.size(0) < n) {
            cpu_buffer = torch::empty({n, NN_INPUT_PLANES, 5, 5}, torch::kFloat32);
        }
        auto batch = cpu_buffer.narrow(0, 0, n);
        batch.zero_();
        return batch;
    }

    inline std::vector<NNOutput> evaluate_nn_input(const torch::Tensor& cpu_batch) {
        torch::NoGradGuard no_grad;
        auto& module = get_evaluator_model();
        auto outputs = module.forward({cpu_batch.to(torch::kCUDA)}).toTuple();

        auto policy_logits = outputs->elements()[0].toTensor();
        auto value_logit = outputs->elements()[1].toTensor();
        // Copy policy and value to the host together, preserving the input row order.
        auto packed = torch::cat({torch::softmax(policy_logits, 1),
                                  torch::sigmoid(value_logit) * 2.0f - 1.0f}, 1).cpu();

        std::vector<NNOutput> results(static_cast<size_t>(cpu_batch.size(0)));
        auto rows = packed.accessor<float, 2>();
        for (size_t i = 0; i < results.size(); ++i) {
            std::copy_n(rows[i].data(), Board::TOTAL_ACTIONS, results[i].policy_probs.begin());
            results[i].value = rows[i][Board::TOTAL_ACTIONS];
        }
        return results;
    }

    inline std::vector<NNOutput> evaluate_boards_nn(const std::vector<const Board*>& boards) {
        if (boards.empty()) return {};

        auto batch = evaluator_input(boards.size());
        auto* base = batch.data_ptr<float>();
        for (size_t i = 0; i < boards.size(); ++i) {
            const Board& board = *boards[i];
            encode_board(board, board.get_current_phase(), base + i * NN_INPUT_PLANES * BOARD_PLANE_SIZE);
        }
        return evaluate_nn_input(batch);
    }

    inline NNOutput evaluate_board_nn(const Board& board, int phase_idx) {
        auto input = evaluator_input(1);
        encode_board(board, phase_idx, input.data_ptr<float>());
        return evaluate_nn_input(input).front();
    }

} // namespace Santorini
