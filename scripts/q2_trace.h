// CPU probe only. Retain bounded aggregates, never prompts or activation arrays.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <ggml-backend.h>

struct RouterTrace {
    enum class Stage { other, probs, topk, routed, shared };

    struct Layer {
        std::array<int, 256> counts{};
        int experts = 0, topk = 0, tokens = 0, ids_tokens = 0;
        int selections = 0, spans = 0, router_spans = 0, shared_spans = 0;
        double entropy = 0, router_s = 0, span_s = 0, shared_s = 0;
        Clock::time_point probs_at{}, topk_at{}, routed_at{};
    };
    std::map<int, Layer> layers;
    const char *error = nullptr;

    bool fail(const char *message) {
        error = message;
        return false;
    }

    static bool capture(ggml_tensor *t, bool ask, void *user) {
        if (ask && std::strncmp(t->name, "ffn_", 4) != 0) return false;
        int layer = -1;
        char extra;
        Stage stage = Stage::other;
        if (std::sscanf(t->name, "ffn_moe_probs-%d%c", &layer, &extra) == 1) stage = Stage::probs;
        else if (std::sscanf(t->name, "ffn_moe_topk-%d%c", &layer, &extra) == 1) stage = Stage::topk;
        else if (std::sscanf(t->name, "ffn_moe_out-%d%c", &layer, &extra) == 1) stage = Stage::routed;
        else if (std::sscanf(t->name, "ffn_shexp_gated-%d%c", &layer, &extra) == 1) stage = Stage::shared;

        if (ask) return stage != Stage::other && layer >= 0 && layer < 64;
        auto &trace = *static_cast<RouterTrace *>(user);
        if (stage == Stage::other || layer < 0 || layer >= 64) return trace.fail("unknown trace stage");
        auto &s = trace.layers[layer];

        if (stage == Stage::routed) {
            if (s.topk_at == Clock::time_point{} || s.routed_at != Clock::time_point{}) {
                return trace.fail("unexpected routed FFN boundary");
            }
            s.span_s += elapsed(s.topk_at);
            ++s.spans;
            s.topk_at = {};
            s.routed_at = Clock::now();
            return true;
        }
        if (stage == Stage::shared) {
            if (s.routed_at == Clock::time_point{}) return trace.fail("unexpected shared FFN boundary");
            s.shared_s += elapsed(s.routed_at);
            ++s.shared_spans;
            s.routed_at = {};
            return true;
        }

        if (!t->buffer || !t->data || !ggml_backend_buffer_is_host(t->buffer) ||
                t->ne[0] < 1 || t->ne[0] > (int64_t)s.counts.size() ||
                t->ne[1] < 1 || t->ne[1] > 16 || t->ne[2] != 1 || t->ne[3] != 1) {
            return trace.fail("unsupported CPU tensor shape or placement");
        }
        if (stage == Stage::probs) {
            if (t->type != GGML_TYPE_F32 || s.probs_at != Clock::time_point{} ||
                    (s.experts && s.experts != t->ne[0])) {
                return trace.fail("unexpected router probability shape or order");
            }
            s.experts = (int)t->ne[0];
        } else {
            if (t->type != GGML_TYPE_I32 || t->ne[0] > s.experts ||
                    (s.topk && s.topk != t->ne[0]) || s.probs_at == Clock::time_point{}) {
                return trace.fail("unexpected router selection shape or order");
            }
            s.topk = (int)t->ne[0];
            s.router_s += elapsed(s.probs_at);
            ++s.router_spans;
            s.probs_at = {};
        }

        for (int j = 0; j < t->ne[1]; ++j) {
            std::array<bool, 256> seen{};
            if (stage == Stage::probs) ++s.tokens;
            else ++s.ids_tokens;
            for (int i = 0; i < t->ne[0]; ++i) {
                const auto *ptr = static_cast<const char *>(t->data) + j*t->nb[1] + i*t->nb[0];
                if (stage == Stage::probs) {
                    float p;
                    std::memcpy(&p, ptr, sizeof p);
                    if (!(p >= 0 && p <= 1)) return trace.fail("invalid router probability");
                    if (p > 0) s.entropy -= p * std::log2(p);
                } else {
                    int32_t id;
                    std::memcpy(&id, ptr, sizeof id);
                    if (id < 0 || id >= s.experts || seen[id]) return trace.fail("invalid routed expert ID");
                    seen[id] = true;
                    ++s.counts[id];
                    ++s.selections;
                }
            }
        }
        if (stage == Stage::probs) s.probs_at = Clock::now();
        else s.topk_at = Clock::now();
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
                << ",\"ids_tokens\":" << s.ids_tokens << ",\"experts\":" << s.experts
                << ",\"topk\":" << s.topk << ",\"selections\":" << s.selections
                << ",\"mean_router_entropy_bits\":" << s.entropy / std::max(1, s.tokens)
                << ",\"probs_to_topk_s\":" << s.router_s << ",\"router_spans\":" << s.router_spans
                << ",\"topk_to_output_s\":" << s.span_s << ",\"spans\":" << s.spans
                << ",\"routed_to_shared_s\":" << s.shared_s << ",\"shared_spans\":" << s.shared_spans
                << ",\"expert_counts\":{";
            bool comma = false;
            for (int i = 0; i < s.experts; ++i) if (s.counts[i]) {
                if (comma) out << ",";
                comma = true;
                out << "\"" << i << "\":" << s.counts[i];
            }
            out << "}}";
        }
        out << "\n}\n";
        out.close();
    }
};
