// SPDX-License-Identifier: Apache-2.0
// One resident llama.cpp sequence. The controller supplies exact token IDs,
// checks temperatures between submissions and records every greedy choice.
#include "llama.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

int main(int argc, char ** argv) try {
    check(argc == 4, "usage: llama-cache MODEL CAPACITY fp16|q8_0");
    const int capacity = std::stoi(argv[2]);
    const std::string format = argv[3];
    check(capacity == 8192 || capacity == 40960, "invalid context size");
    check(format == "fp16" || format == "q8_0", "invalid cache type");

    llama_backend_init();
    {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        check(bool(model), "model load failed");
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        auto cp = llama_context_default_params();
        cp.n_ctx = capacity;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_threads = cp.n_threads_batch = 12;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = format == "fp16" ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
        cp.no_perf = true;
        auto chain = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>(
            llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
        check(bool(chain), "sampler init failed");
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
        llama_sampler_seq_config sampler{0, chain.get()};
        cp.n_samplers = 1;
        cp.samplers = &sampler;
        cp.n_outputs_max_per_seq = 1;
        auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
            llama_init_from_model(model.get(), cp), llama_free);
        check(ctx && int(llama_n_ctx_seq(ctx.get())) == capacity, "wrong context size");
        auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        auto mem = llama_get_memory(ctx.get());
        check(bool(batch) && mem, "missing batch or memory");
        auto pos = [&]() { return llama_memory_seq_pos_max(mem, 0) + 1; };
        auto run = [&](const llama_token * tokens, int start, int size) {
            llama_batch_ext_clear(batch.get());
            for (int j = 0; j < size; ++j) {
                llama_pos p = start + j;
                int i = llama_batch_ext_add_token(batch.get(), 0, tokens[j]);
                check(i >= 0 && llama_batch_ext_set_pos(batch.get(), i, &p), "batch position");
                check(llama_batch_ext_set_output_logits(batch.get(), i, j + 1 == size), "logits");
            }
            check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                  "llama_process failed");
            llama_synchronize(ctx.get());
            llama_token tok = llama_get_sampled_token_ith(ctx.get(), size - 1);
            check(tok >= 0 && tok < vocab, "no backend sample");
            return tok;
        };
        std::cout << std::setprecision(11) << "{\"ready\":" << capacity << "}" << std::endl;
        std::string op;
        while (std::cin >> op) {
            if (op == "clear") {
                llama_memory_clear(mem, true);
                llama_synchronize(ctx.get());
                check(pos() == 0, "cache not cleared");
                std::cout << "{\"length\":0}" << std::endl;
                continue;
            }
            int start = 0, n = 0;
            check(bool(std::cin >> start >> n), "missing command parameters");
            check(start >= 0 && start < capacity && n > 0 && n <= 512 && start + n <= capacity,
                  "out of bounds");
            std::vector<llama_token> ids(n);
            for (auto & id : ids) {
                check(bool(std::cin >> id) && id >= 0 && id < vocab, "invalid token");
            }
            if (op == "extend") {
                check(pos() == start, "unexpected offset");
                auto tok = run(ids.data(), start, n);
                check(pos() == start + n, "incomplete extension");
                std::cout << "{\"length\":" << pos() << ",\"id\":" << tok << "}" << std::endl;
                continue;
            }
            check(op == "replay" && n == 64 && (pos() == start || pos() == start + n),
                  "expected a fixed 64-token continuation");
            check(llama_memory_seq_rm(mem, 0, start, -1), "cannot rewind");
            llama_synchronize(ctx.get());
            check(pos() == start, "failed to rewind");
            using clock = std::chrono::steady_clock;
            std::vector<llama_token> out(n);
            const auto t = clock::now();
            for (int j = 0; j < n; ++j) out[j] = run(&ids[j], start + j, 1);
            const double ms = std::chrono::duration<double, std::milli>(clock::now() - t).count();
            check(pos() == start + n, "cache did not advance");
            std::cout << "{\"length\":" << pos() << ",\"ms\":" << ms << ",\"top1\":[";
            for (int j = 0; j < n; ++j) std::cout << (j ? "," : "") << out[j];
            std::cout << "]}" << std::endl;
        }
        check(std::cin.eof(), "invalid command");
    }
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
