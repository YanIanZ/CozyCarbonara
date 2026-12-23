// Reference CPU implementation for the tiny CozyMind bank.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
float dot(const float *a, const float *b, int count) {
    float value = 0;
    for (int i = 0; i < count; ++i) value += a[i] * b[i];
    return value;
}
}

// Tensor layout is row-major F32. Router probabilities use the entire bank.
extern "C" int cozymind_forward(
    const float *input, const float *router, const float *gate, const float *up, const float *down,
    float *output, int *selected, int n, int d, int m, int experts, int top_k, float residual_logit) {
    if (!input || !router || !gate || !up || !down || !output || !selected ||
        n <= 0 || d <= 0 || m <= 0 || experts <= 0 || top_k <= 0 || top_k > experts) return 1;
    std::vector<int> order(experts);
    std::vector<float> probability(experts), hidden(m);
    const float scale = 1.0f / (1.0f + std::exp(-residual_logit));
    for (int token = 0; token < n; ++token) {
        const float *x = input + token*d;
        float *y = output + token*d;
        std::fill_n(y, d, 0.0f);
        std::iota(order.begin(), order.end(), 0);
        for (int i = 0; i < experts; ++i) probability[i] = dot(x, router + i*d, d);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return probability[a] > probability[b]; });
        const float maximum = probability[order.front()];
        float sum = 0;
        for (float &p : probability) {
            p = std::exp(p - maximum);
            sum += p;
        }
        for (int slot = 0; slot < top_k; ++slot) {
            const int expert = order[slot];
            selected[token*top_k + slot] = expert;
            const int offset = expert*m*d;
            for (int i = 0; i < m; ++i) {
                const float g = dot(x, gate + offset + i*d, d);
                hidden[i] = (g / (1.0f + std::exp(-g))) * dot(x, up + offset + i*d, d);
            }
            for (int i = 0; i < d; ++i) y[i] += probability[expert] / sum * dot(hidden.data(), down + offset + i*m, m);
        }
        for (int i = 0; i < d; ++i) y[i] *= scale;
    }
    return 0;
}
