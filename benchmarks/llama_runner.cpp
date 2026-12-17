// SPDX-License-Identifier: Apache-2.0
// Pinned llama.cpp API. Single resident model, one sequence, deterministic
// teacher-forced inputs. Both runtimes return a host top-1 after each call.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char **argv) try {
    check(argc == 6 || argc == 7, "usage: llama-runner MODEL FIXTURE N_PROMPT REPS WARMUP [SCORES]");
    std::ofstream scores;
    if (argc == 7) {
        scores.open(argv[6]);
        check(bool(scores), "cannot open scores file");
    }
    const int pp = std::stoi(argv[3]), reps = std::stoi(argv[4]), warmup = std::stoi(argv[5]);
    std::ifstream file(argv[2]);
    std::vector<llama_token> ids;
    for (llama_token token; file >> token;) ids.push_back(token);
    const int n = int(ids.size());
    check(file.eof() && pp > 0 && n > pp && n <= 4096 && reps > 0 && warmup >= 0, "invalid fixture or counts");
    llama_backend_init();
    {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        check(bool(model), "model load failed");
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        for (int id : ids) check(id >= 0 && id < vocab, "invalid input token");
        auto cp = llama_context_default_params();
        cp.n_ctx = ((n+255)/256)*256;
        cp.n_batch = std::max(512,pp);
        cp.n_ubatch = 512;
        cp.n_threads = cp.n_threads_batch = 12;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.no_perf = true;
        auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
            llama_init_from_model(model.get(), cp), llama_free);
        check(bool(ctx), "context init failed");
        auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        check(bool(batch), "batch init failed");
        auto run = [&](int start, int end) {
            llama_batch_ext_clear(batch.get());
            for (llama_pos p=start; p<end; ++p) {
                int i = llama_batch_ext_add_token(batch.get(), 0, ids[p]);
                check(i>=0 && llama_batch_ext_set_pos(batch.get(),i,&p), "batch position error");
                check(llama_batch_ext_set_output_logits(batch.get(),i,p==end-1), "batch output error");
            }
            check(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"decode failed");
            llama_synchronize(ctx.get());
            const auto logits = llama_get_logits_ith(ctx.get(),-1);
            check(logits != nullptr,"missing final logits");
            const auto best = std::max_element(logits,logits+vocab);
            check(std::isfinite(*best),"nonfinite output");
            if (scores.is_open()) {
                // Collect margins only in a separate, untimed quality run.
                std::vector<int> order(vocab);
                std::iota(order.begin(),order.end(),0);
                std::partial_sort(order.begin(),order.begin()+5,order.end(),
                                  [=](int a,int b) {return logits[a]>logits[b];});
                double den = 0.;
                for(int j=0;j<vocab;++j) den+=std::exp(double(logits[j]-*best));
                scores << std::setprecision(10) << "{\"index\":" << end-pp << ",\"top\":[";
                for(int j=0;j<5;++j) {
                    int id=order[j];
                    scores << (j?",":"") << "[" << id << "," << logits[id] << "]";
                }
                scores << "]";
                if (end<n) scores << ",\"nll\":" << std::log(den)+*best-logits[ids[end]];
                scores << "}\n";
            }
            return int(best-logits);
        };
        for (int iter=-warmup; iter<reps; ++iter) {
            llama_memory_clear(llama_get_memory(ctx.get()),false);
            llama_synchronize(ctx.get());
            std::vector<int> predicted(n-pp+1);
            auto t = Clock::now();
            predicted[0] = run(0,pp);
            auto u = Clock::now();
            for (int i=pp; i<n; ++i) predicted[i-pp+1]=run(i,i+1);
            auto v = Clock::now();
            std::cout << std::setprecision(10) << "{\"iteration\":" << iter
                      << ",\"first_ms\":" << ms(t,u)
                      << ",\"decode_ms\":" << ms(u,v) << ",\"top1\":[";
            for (size_t i=0; i<predicted.size(); ++i) std::cout << (i?",":"") << predicted[i];
            std::cout << "]}" << std::endl;
        }
    }
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
