// SPDX-License-Identifier: Apache-2.0
// Compare serial requests with and without a prefilled prefix on upstream
// llama.cpp. Keep an immutable sequence zero. Copy it on-device for each
// request with llama_memory_seq_cp, including the recurrent state.
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char **argv) try {
    check(argc == 6, "usage: llama-route-prefix MODEL FIXTURE PREFIX_LENGTH REPS WARMUP");
    const int shared = std::stoi(argv[3]), reps = std::stoi(argv[4]), warmup = std::stoi(argv[5]);
    check(shared >= 0 && shared < 512 && reps > 0 && warmup >= 0, "invalid counts");
    std::ifstream file(argv[2]);
    std::array<int,3> keys;
    for (auto &k : keys) check(bool(file >> k), "expected three label IDs");
    std::vector<Tokens> requests;
    for (int n; file >> n;) {
        check(n > shared && n <= 512, "invalid request length");
        Tokens row(n);
        for (auto &v : row) check(bool(file >> v), "truncated ID list");
        if (!requests.empty()) {
            check(std::equal(row.begin(),row.begin()+shared,requests[0].begin()),"prefix mismatch");
        }
        requests.push_back(std::move(row));
    }
    check(file.eof() && !requests.empty(), "invalid route fixture");
    llama_backend_init();
    {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        check(bool(model), "model load failed");
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        for (auto k : keys) check(k >= 0 && k < vocab, "label ID outside vocabulary");
        for (const auto &row : requests) {
            for (auto v : row) check(v >= 0 && v < vocab, "token ID outside vocabulary");
        }
        auto cp = llama_context_default_params();
        cp.n_seq_max = shared ? 2 : 1;
        cp.kv_unified = true;
        cp.n_ctx = 512 * cp.n_seq_max;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_threads = cp.n_threads_batch = 12;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.no_perf = true;
        auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
            llama_init_from_model(model.get(),cp), llama_free);
        check(bool(ctx),"context init failed");
        const auto mem = llama_get_memory(ctx.get());
        auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        check(mem && batch, "memory or batch unavailable");
        auto eval = [&](const Tokens &ids, int seq, int start, int end) {
            llama_batch_ext_clear(batch.get());
            for (llama_pos p=start;p<end;++p) {
                int i=llama_batch_ext_add_token(batch.get(),seq,ids[p]);
                check(i>=0 && llama_batch_ext_set_pos(batch.get(),i,&p),"batch position");
                check(llama_batch_ext_set_output_logits(batch.get(),i,p==end-1),"batch output");
            }
            check(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"decode failed");
            llama_synchronize(ctx.get());
            const auto logits = llama_get_logits_ith(ctx.get(),-1);
            check(logits != nullptr,"missing output");
            int best=0;
            for (int i=0;i<3;++i) {
                check(std::isfinite(logits[keys[i]]),"invalid score");
                if (logits[keys[i]] > logits[keys[best]]) best=i;
            }
            return best;
        };
        if (shared) eval(requests[0],0,0,shared);
        for (int i=-warmup;i<reps;++i) {
            for (size_t q=0;q<requests.size();++q) {
                const auto start=Clock::now();
                if (shared) {
                    check(llama_memory_seq_rm(mem,1,-1,-1),"cannot clear prior request");
                    llama_memory_seq_cp(mem,0,1,-1,-1);
                } else {
                    llama_memory_clear(mem,false);
                }
                int winner=eval(requests[q],shared ? 1 : 0,shared,int(requests[q].size()));
                double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                std::cout << std::setprecision(10) << "{\"iteration\":" << i
                          << ",\"query\":" << q << ",\"label\":" << winner
                          << ",\"ms\":" << ms << "}" << std::endl;
            }
        }
    }
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
