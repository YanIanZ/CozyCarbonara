// Compile against the pinned ggml-base library. No model or native inference.
#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

#include "q2_trace.h"

int main() {
    RouterTrace trace;
    ggml_tensor t{};
    std::strcpy(t.name, "ffn_moe_probs-100");
    assert(!RouterTrace::capture(&t, true, &trace));
    std::strcpy(t.name, "ffn_moe_probs-0");
    assert(RouterTrace::capture(&t, true, &trace));
    assert(!trace.error);
    assert(!RouterTrace::capture(&t, false, &trace));
    assert(trace.error && std::string(trace.error) == "unsupported CPU tensor shape or placement");
    std::strcpy(t.name, "ffn_moe_out-0");
    assert(!RouterTrace::capture(&t, false, &trace));
    assert(std::string(trace.error) == "unexpected routed FFN boundary");
}
