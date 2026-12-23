// Native fixed-token control for llama.cpp 7b923e60a (no sampler or template).
#include <llama.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#ifndef _WIN32
#include <sys/resource.h>
#endif

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

#ifdef COZY_TRACE
#include "q2_trace.h"
#include "q1_activation_trace.h"
#endif

int main(int argc, char **argv) {
    if (argc < 6) return 1; // model, output, repeats, token IDs...
    int prefill = 2;
    if (const char *value = std::getenv("COZY_Q1_PREFILL")) {
        char *end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value || *end || parsed < 1 || parsed > 16 || parsed > argc - 4) return 14;
        prefill = (int) parsed;
    }
    const int repeats = std::atoi(argv[3]);
    if (repeats < 1 || repeats > 64) return 15;
    llama_backend_init();
    if (!llama_supports_mmap()) return 2;
    std::fprintf(stderr, "COZY_CPU_INFO %s\n", llama_print_system_info());
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.lazy_mode = LLAMA_LAZY_MODE_ON;
    params.use_extra_bufts = false;
    const bool metadata_only = std::getenv("COZY_Q1_METADATA_ONLY") != nullptr;
    if (metadata_only) {
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.no_alloc = true;
        params.load_mtp = true;
    }
    // A single explicit research override keeps each variant independent.
    llama_model_kv_override overrides[2]{};
    const auto set_int = [&](const char *key, int64_t value) {
        std::strcpy(overrides[0].key, key);
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        overrides[0].val_i64 = value;
    };
    const auto set_bool = [&](const char *key) {
        std::strcpy(overrides[0].key, key);
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
        overrides[0].val_bool = true;
    };
    if (const char *mode = std::getenv("COZY_Q1_VARIANT")) {
        const std::string variant(mode);
        if (variant == "engram") set_bool("cozyqwen.engram_incremental");
        else if (variant == "delta") set_bool("cozyqwen.delta_joint_norm");
        else if (variant == "attention") set_int("cozyqwen.attention_budget", 4);
        else if (variant == "moe") set_int("cozyqwen.moe_budget", 4);
        else if (variant == "latent") set_int("cozyqwen.latent_blend_percent", 10);
        else if (variant == "residual") set_int("cozyqwen.residual_ffn_percent", 90);
        else if (variant == "invalid-schema") set_int("cozyqwen.schema_version", 2);
        else return 11;
        params.kv_overrides = overrides;
    }
    const auto start = Clock::now();
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 3;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    char arch[64]{};
    char schema[16]{};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch);
    llama_model_meta_val_str(model, "cozyqwen.schema_version", schema, sizeof schema);
    if (metadata_only) {
        const bool reserve_graphs = std::getenv("COZY_Q1_RESERVE_GRAPHS") != nullptr;
        if (reserve_graphs) {
            auto setup = llama_context_default_params();
            setup.n_ctx = 2048;
            setup.n_batch = setup.n_ubatch = 16;
            setup.n_threads = setup.n_threads_batch = 4;
            setup.offload_kqv = setup.op_offload = false;
            auto * trunk = llama_init_from_model(model, setup);
            if (!trunk) return 12;
            llama_free(trunk);
            setup.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            auto * mtp = llama_init_from_model(model, setup);
            if (!mtp) return 13;
            llama_free(mtp);
        }
        std::cout << "{\"architecture\":\"" << arch << "\",\"schema\":\"" << schema
                  << "\",\"vocab\":" << vocab << ",\"context\":" << llama_model_n_ctx_train(model)
                  << ",\"trunk_layers\":" << llama_model_n_layer(model)
                  << ",\"mtp_layers\":" << llama_model_n_layer_nextn(model)
                  << ",\"graphs_reserved\":" << (reserve_graphs ? "true" : "false") << "}\n";
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    std::cout << "{\"load_s\":" << elapsed(start) << ",\"vocab\":" << vocab
              << ",\"architecture\":\"" << arch << "\",\"schema\":\"" << schema << "\""
              << ",\"runs\":[";
    std::ofstream raw(argv[2], std::ios::binary);
    raw.exceptions(std::ios::badbit | std::ios::failbit);
    auto cfg = llama_context_default_params();
    cfg.n_ctx = 2048;
    cfg.n_batch = cfg.n_ubatch = 16;
    cfg.n_threads = cfg.n_threads_batch = 4;
    cfg.offload_kqv = cfg.op_offload = false;
    cfg.type_k = cfg.type_v = GGML_TYPE_F16;
#ifdef COZY_TRACE
    RouterTrace trace;
    ActivationTrace activations;
    const bool record_activations = std::getenv("COZY_Q1_ACTIVATIONS") != nullptr;
    if (record_activations && repeats != 1) return 18;
    const char *flag = std::getenv("COZY_TRACE_ON");
    const char *schedule = std::getenv("COZY_Q2_ORDER");
    const std::string modes = schedule ? schedule : std::string(repeats, flag && std::string(flag) == "1" ? '1' : '0');
    if (modes.size() != (size_t) repeats || modes.find_first_not_of("01") != std::string::npos) return 16;
    const bool traces = modes.find('1') != std::string::npos;
    if (traces && record_activations) return 18;
#endif
    for (int run = 0; run < repeats; ++run) {
#ifdef COZY_TRACE
        const bool enabled = modes[run] == '1';
        cfg.cb_eval = enabled ? RouterTrace::capture : nullptr;
        cfg.cb_eval_user_data = enabled ? &trace : nullptr;
        if (record_activations) {
            cfg.cb_eval = ActivationTrace::capture;
            cfg.cb_eval_user_data = &activations;
        }
#endif
#ifndef _WIN32
        struct rusage before{};
        getrusage(RUSAGE_SELF, &before);
#endif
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
            if (i < 4 + prefill - 1) continue;
            if (!llama_batch_ext_set_output_logits(batch, idx, true)) return 8;
#ifdef COZY_TRACE
            if (record_activations) activations.position = pos;
#endif
            const auto step = Clock::now();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 9;
#ifdef COZY_TRACE
            if (enabled && trace.error) {
                std::fprintf(stderr, "COZY_TRACE_ERROR %s\n", trace.error);
                return 17;
            }
            if (record_activations && activations.error) {
                std::fprintf(stderr, "COZY_ACTIVATION_ERROR %s\n", activations.error);
                return 19;
            }
#endif
            const float *logits = llama_get_logits_ith(ctx, idx);
            if (!logits) return 10;
            std::cout << (i > 4 + prefill - 1 ? "," : "") << elapsed(step);
            raw.write(reinterpret_cast<const char *>(logits), vocab * sizeof(float));
            llama_batch_ext_clear(batch);
        }
        std::cout << "]";
#ifdef COZY_TRACE
        std::cout << ",\"hook\":" << (enabled ? "true" : "false");
#endif
#ifndef _WIN32
        struct rusage after{};
        getrusage(RUSAGE_SELF, &after);
#ifdef __APPLE__
        constexpr long rss_scale = 1;
#else
        constexpr long rss_scale = 1024;
#endif
        std::cout << ",\"minor_faults\":" << after.ru_minflt - before.ru_minflt
                  << ",\"major_faults\":" << after.ru_majflt - before.ru_majflt
                  << ",\"process_peak_rss_bytes\":" << after.ru_maxrss * rss_scale;
#endif
        std::cout << "}";
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
    raw.close();
    std::cout << "]}\n";
#ifdef COZY_TRACE
    if (traces) trace.save(std::string(argv[2]) + ".json");
    if (record_activations) {
        if (activations.observations.empty()) return 20;
        activations.save(std::string(argv[2]) + ".activations.json");
    }
#endif
    llama_model_free(model);
    llama_backend_free();
}
