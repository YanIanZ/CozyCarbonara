// Native fixed-token control for llama.cpp 7b923e60a (no sampler or template).
#include <llama.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

#ifdef COZY_TRACE
#include "q2_trace.h"
#endif

int main(int argc, char **argv) {
    if (argc < 6) return 1; // model, output, repeats, token IDs...
    llama_backend_init();
    if (!llama_supports_mmap()) return 2;
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.lazy_mode = LLAMA_LAZY_MODE_ON;
    params.use_extra_bufts = false;
    const auto start = Clock::now();
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 3;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::cout << "{\"load_s\":" << elapsed(start) << ",\"vocab\":" << vocab
              << ",\"runs\":[";
    std::ofstream raw(argv[2], std::ios::binary);
    raw.exceptions(std::ios::badbit | std::ios::failbit);
    auto cfg = llama_context_default_params();
    cfg.n_ctx = 2048;
    cfg.n_batch = cfg.n_ubatch = 16;
    cfg.n_threads = cfg.n_threads_batch = 4;
    cfg.offload_kqv = cfg.op_offload = false;
#ifdef COZY_TRACE
    RouterTrace trace;
    const char *flag = std::getenv("COZY_TRACE_ON");
    const bool enabled = flag && std::string(flag) == "1";
    if (enabled) cfg.cb_eval = RouterTrace::capture;
    cfg.cb_eval_user_data = &trace;
#endif
    for (int run = 0; run < std::atoi(argv[3]); ++run) {
        const auto init = Clock::now();
        auto *ctx = llama_init_from_model(model, cfg);
        if (!ctx) return 4;
        auto *batch = llama_batch_ext_init(ctx);
        if (!batch) return 5;
        std::cout << (run ? "," : "") << "{\"context_s\":" << elapsed(init) << ",\"step_s\":[";
        // Batch the prefix, then decode one fixed token at a time.
        for (int i = 4; i < argc; ++i) {
            const llama_token id = std::atoi(argv[i]);
            const llama_pos pos = i - 4;
            if (id < 0 || id >= vocab) return 6;
            const int idx = llama_batch_ext_add_token(batch, 0, id);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) return 7;
            if (i == 4) continue;
            if (!llama_batch_ext_set_output_logits(batch, idx, true)) return 8;
            const auto step = Clock::now();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 9;
            const float *logits = llama_get_logits_ith(ctx, idx);
            if (!logits) return 10;
            std::cout << (i > 5 ? "," : "") << elapsed(step);
            raw.write(reinterpret_cast<const char *>(logits), vocab * sizeof(float));
            llama_batch_ext_clear(batch);
        }
        std::cout << "]}";
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
    raw.close();
    std::cout << "]}\n";
#ifdef COZY_TRACE
    if (enabled) trace.save(std::string(argv[2]) + ".json");
#endif
    llama_model_free(model);
    llama_backend_free();
}
