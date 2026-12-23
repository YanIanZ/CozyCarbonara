// Debug-only CPU activation fingerprints. No activation or token values are persisted.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <ggml-backend.h>

struct ActivationTrace {
    struct Observation {
        std::string name;
        std::array<int64_t, 4> shape;
        ggml_type type;
        int position;
        uint64_t fingerprint;
        float lo, hi;
        double mean;
    };
    std::vector<Observation> observations;
    int position = 0;
    const char *error = nullptr;

    static bool selected(const char *name) {
        static constexpr std::array names = {
            "model.input_embed", "ple_embd", "hc_init", "hc_mixed", "ple_gate",
            "linear_attn_out", "attn_output", "indexer_top_k", "ffn_moe_probs",
            "ffn_moe_topk", "ffn_moe_out", "ffn_shexp_gated", "l_last",
            "result_norm", "result_output"
        };
        return std::any_of(names.begin(), names.end(), [&](const char *prefix) {
            const size_t n = std::strlen(prefix);
            return std::strncmp(name, prefix, n) == 0 && (name[n] == '\0' || name[n] == '-');
        });
    }

    static bool capture(ggml_tensor *tensor, bool ask, void *user) {
        if (ask) return selected(tensor->name);
        auto &trace = *static_cast<ActivationTrace *>(user);
        const size_t element = ggml_type_size(tensor->type);
        const int64_t count = ggml_nelements(tensor);
        if (!tensor->buffer || !tensor->data || !ggml_backend_buffer_is_host(tensor->buffer) ||
                (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_I32) ||
                !selected(tensor->name) || count < 1 || count > (1 << 22) || trace.observations.size() >= 4096) {
            trace.error = "unsupported tensor or activation trace budget exceeded";
            return false;
        }
        Observation item{tensor->name, {}, tensor->type, trace.position, 14695981039346656037ULL,
                         std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), 0};
        for (int axis = 0; axis < 4; ++axis) item.shape[axis] = tensor->ne[axis];
        const auto *data = static_cast<const unsigned char *>(tensor->data);
        for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1)
        for (int64_t i0 = 0; i0 < tensor->ne[0]; ++i0) {
            const auto *ptr = data + i3*tensor->nb[3] + i2*tensor->nb[2] + i1*tensor->nb[1] + i0*tensor->nb[0];
            for (size_t byte = 0; byte < element; ++byte) {
                item.fingerprint ^= ptr[byte];
                item.fingerprint *= 1099511628211ULL;
            }
            float scalar;
            if (tensor->type == GGML_TYPE_F32) std::memcpy(&scalar, ptr, sizeof scalar);
            else {
                int32_t integer;
                std::memcpy(&integer, ptr, sizeof integer);
                scalar = static_cast<float>(integer);
            }
            if (!std::isfinite(scalar)) {
                trace.error = "non-finite observed activation";
                return false;
            }
            item.lo = std::min(item.lo, scalar);
            item.hi = std::max(item.hi, scalar);
            item.mean += scalar;
        }
        item.mean /= count;
        trace.observations.push_back(std::move(item));
        return true;
    }

    void save(const std::string &path) const {
        std::ofstream file(path);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << "[";
        bool comma = false;
        for (const auto &item : observations) {
            if (comma) file << ",";
            comma = true;
            file << "\n{\"name\":\"" << item.name << "\",\"position\":" << item.position
                 << ",\"shape\":[" << item.shape[0] << "," << item.shape[1] << ","
                 << item.shape[2] << "," << item.shape[3] << "],\"dtype\":\""
                 << ggml_type_name(item.type) << "\",\"fnv1a64\":\"" << std::hex << item.fingerprint
                 << std::dec << "\",\"min\":" << item.lo << ",\"max\":" << item.hi
                 << ",\"mean\":" << item.mean << "}";
        }
        file << "\n]\n";
        file.close();
    }
};
