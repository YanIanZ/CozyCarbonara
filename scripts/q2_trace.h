// CPU probe only. Retain bounded aggregates, never prompts or activation arrays.
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <ggml-backend.h>

struct RouterTrace {
    struct Layer {
        std::array<int, 256> counts{};
        int tokens = 0, selections = 0, spans = 0;
        double entropy = 0, span_s = 0;
        Clock::time_point start{};
    };
    std::map<int, Layer> layers;

    static bool capture(ggml_tensor *t, bool ask, void *user) {
        int layer = -1;
        char extra;
        const bool scores = std::sscanf(t->name, "ffn_moe_probs-%d%c", &layer, &extra) == 1;
        const bool ids = std::sscanf(t->name, "ffn_moe_topk-%d%c", &layer, &extra) == 1;
        const bool end = std::sscanf(t->name, "ffn_moe_out-%d%c", &layer, &extra) == 1;
        if (ask) return (scores || ids || end) && layer >= 0 && layer < 64;
        auto &s = static_cast<RouterTrace *>(user)->layers[layer];
        if (end) {
            if (s.start != Clock::time_point{}) {
                s.span_s += elapsed(s.start);
                ++s.spans;
                s.start = {};
            }
            return true;
        }
        if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) ||
            t->ne[1] > 16 || t->ne[2] != 1 || t->ne[3] != 1 ||
            (scores && (t->type != GGML_TYPE_F32 || t->ne[0] != 256)) ||
            (ids && (t->type != GGML_TYPE_I32 || t->ne[0] != 8))) return false;
        for (int j = 0; j < t->ne[1]; ++j) {
            if (scores) ++s.tokens;
            for (int i = 0; i < t->ne[0]; ++i) {
                const auto *ptr = static_cast<const char *>(t->data) + j*t->nb[1] + i*t->nb[0];
                if (scores) {
                    float p;
                    std::memcpy(&p, ptr, sizeof p);
                    if (!(p >= 0 && p <= 1)) return false;
                    if (p > 0) s.entropy -= p * std::log2(p);
                } else {
                    int32_t id;
                    std::memcpy(&id, ptr, sizeof id);
                    if (id < 0 || id >= 256) return false;
                    ++s.counts[id];
                    ++s.selections;
                }
            }
        }
        if (ids) s.start = Clock::now();
        return true;
    }

    void save(const std::string &path) const {
        std::ofstream out(path);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << "{";
        bool first = true;
        for (const auto &[id, s] : layers) {
            if (!first) out << ",";
            first = false;
            out << "\n\"" << id << "\":{\"tokens\":" << s.tokens
                << ",\"selections\":" << s.selections << ",\"mean_router_entropy_bits\":"
                << s.entropy / std::max(1, s.tokens) << ",\"topk_to_output_s\":" << s.span_s
                << ",\"spans\":" << s.spans << ",\"expert_counts\":{";
            bool comma = false;
            for (int i = 0; i < 256; ++i) if (s.counts[i]) {
                if (comma) out << ",";
                out << "\"" << i << "\":" << s.counts[i];
                comma = true;
            }
            out << "}}";
        }
        out << "\n}\n";
        out.close();
    }
};
