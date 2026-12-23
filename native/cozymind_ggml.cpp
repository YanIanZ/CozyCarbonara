// Research F32 CPU graph for the toy bank at llama.cpp 7b923e60.
// The caller verifies the tensor inventory before handing over contiguous buffers.
#include <ggml.h>
#include <ggml-cpu.h>
#include <cmath>
#include <cstring>
#include <memory>

extern "C" int cozymind_forward(
    const float *input, const float *router, const float *gate, const float *up, const float *down,
    float *output, int *selected, int n, int d, int m, int experts, int top_k, float residual_logit) {
    if (!input || !router || !gate || !up || !down || !output || !selected ||
        n < 1 || n > 512 || d != 16 || m != 12 || experts != 4 ||
        top_k < 1 || top_k > 2 || !std::isfinite(residual_logit)) return 1;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> arena(
        ggml_init({8u << 20, nullptr, false}), ggml_free);
    auto *ctx = arena.get();
    if (!ctx) return 2;
    auto tensor = [&](const float *data, int x, int y, int z, const char *name) {
        auto *t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, x, y, z);
        std::memcpy(t->data, data, ggml_nbytes(t));
        return ggml_set_name(t, name);
    };
    auto *x = tensor(input, d, n, 1, "logical_hidden");
    auto *r = tensor(router, d, experts, 1, "bank.router.weight");
    auto *prob = ggml_soft_max(ctx, ggml_mul_mat(ctx, r, x));
    auto *ids = ggml_cont(ctx, ggml_argsort_top_k(ctx, prob, top_k));
    ggml_set_name(ids, "cozymind_topk-0");
    auto *weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, prob, 1, experts, n), ids);
    auto *rows = ggml_reshape_3d(ctx, x, d, 1, n);
    auto *g = ggml_mul_mat_id(ctx, tensor(gate, d, m, experts, "bank.gate"), rows, ids);
    auto *u = ggml_mul_mat_id(ctx, tensor(up, d, m, experts, "bank.up"), rows, ids);
    auto *h = ggml_mul(ctx, ggml_silu(ctx, g), u);
    auto *y = ggml_mul_mat_id(ctx, tensor(down, m, d, experts, "bank.down"), h, ids);
    auto *weighted = ggml_mul(ctx, y, weights);
    auto *sum = ggml_view_2d(ctx, weighted, d, n, weighted->nb[2], 0);
    if (top_k == 2) {
        auto *second = ggml_view_2d(ctx, weighted, d, n, weighted->nb[2], weighted->nb[1]);
        sum = ggml_add(ctx, sum, second);
    }
    auto *out = ggml_scale(ctx, sum, 1.0f / (1.0f + std::exp(-residual_logit)));
    ggml_set_name(out, "cozymind_residual-0");
    auto *graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, out);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) return 3;
    std::memcpy(output, out->data, ggml_nbytes(out));
    std::memcpy(selected, ids->data, ggml_nbytes(ids));
    return 0;
}
