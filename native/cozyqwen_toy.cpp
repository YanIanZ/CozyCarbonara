// U-M4, single-instance F32 CPU reference. Input is a trusted test harness, not a service.
#include <CommonCrypto/CommonDigest.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using J = nlohmann::json;
using V = std::vector<float>;
using S = std::string;

void require(bool value) {
    if (!value) throw std::runtime_error("invalid unified toy request or artifact");
}
S read_file(const S &name) {
    std::ifstream file(name, std::ios::binary | std::ios::ate);
    require(file && file.tellg() > 0 && file.tellg() <= 65536);
    S bytes(static_cast<size_t>(file.tellg()), '\0');
    file.seekg(0);
    require(bool(file.read(bytes.data(), bytes.size())));
    return bytes;
}
S digest(const S &bytes) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), hash);
    S result;
    for (auto byte : hash) {
        result += "0123456789abcdef"[byte >> 4];
        result += "0123456789abcdef"[byte & 15];
    }
    return result;
}
V softmax(V x) {
    float maximum = *std::max_element(x.begin(), x.end()), sum = 0;
    for (float &v : x) sum += (v = std::exp(v - maximum));
    for (float &v : x) v /= sum;
    return x;
}
float silu(float v) { return v / (1.f + std::exp(-v)); }
void add(V &x, const V &y, float scale = 1) {
    require(x.size() == y.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] += scale*y[i];
}
float dot(const float *a, const V &b) {
    return std::inner_product(b.begin(), b.end(), a, 0.f);
}

struct Decoder {
    std::map<S, V> w;
    V mix, inject;
    std::vector<V> keys, values;
    V goal;
    std::vector<int> native_ids, mind_ids;

    explicit Decoder(const S &expected) {
        const auto manifest = read_file("manifest.json");
        require(digest(manifest) == expected);
        const auto m = J::parse(manifest);
        const auto config = read_file("config.json"), tok = read_file("tokenizer.json");
        const auto bytes = read_file("model.safetensors");
        require(m.at("model_id") == "CozyQwen-Toy" && m.at("artifact_kind") == "base" &&
                m.at("architecture").at("id") == "cozyqwen" && m.at("architecture").at("version") == 2 &&
                m.at("architecture").at("config_sha256") == digest(config) &&
                m.at("runtime").at("backend") == "cozy-cpu-toy" && m.at("runtime").at("abi") == 1 &&
                m.at("parent_artifact").is_null() && m.at("release_stage") == "research" &&
                m.at("tokenizer_sha256") == digest(tok) && m.at("weights_sha256") == digest(bytes));
        const J required = {{"model_type","cozyqwen"},{"architecture_version",2},{"profile","toy"},
            {"hidden_size",16},{"expert_width",12},{"expert_count",4},{"vocab",17},{"top_k",1},
            {"native_top_k",2},{"anchor","cozy.anchor/v1"},{"max_context",64},{"insertion","post_ffn"}};
        require(J::parse(config) == required);
        const auto ids = J::parse(tok);
        require(ids.size() == 17);
        for (int i=0; i<17; ++i) require(ids.at(i) == i);
        uint64_t length;
        require(bytes.size() >= 8);
        std::memcpy(&length, bytes.data(), 8);
        require(length <= bytes.size()-8);
        auto header = J::parse(bytes.substr(8, length));
        auto tensor = [&](S name, std::vector<size_t> dims) {
            auto t = header.at(name);
            size_t n = std::accumulate(dims.begin(), dims.end(), size_t(1), std::multiplies<size_t>());
            const auto start = t.at("data_offsets").at(0).get<size_t>();
            const auto end = t.at("data_offsets").at(1).get<size_t>();
            require(t.at("dtype") == "F32" && t.at("shape") == dims &&
                end <= bytes.size()-8-length && start <= end && end-start == n*sizeof(float));
            V &data = w[name];
            data.resize(n);
            std::memcpy(data.data(), bytes.data()+8+length+start, n*sizeof(float));
            for (float x : data) require(std::isfinite(x));
            header.erase(name);
        };
        tensor("embed.weight",{17,16});
        tensor("final.weight",{17,16});
        for (S key : {"query","key","value","attn_out","shared.0","shared.2","anchor"})
            tensor(key+".weight",{16,16});
        for (S prefix : {"native.","cozymind.bank."}) {
            size_t e = prefix == "native." ? 3 : 4;
            tensor(prefix+"router.weight",{e,16});
            tensor(prefix+"gate",{e,12,16});
            tensor(prefix+"up",{e,12,16});
            tensor(prefix+"down",{e,16,12});
        }
        tensor("cozymind.residual_logit",{});
        tensor("mix_logits",{4});
        tensor("inject_logits",{4});
        require(header.empty());
        mix = softmax(w.at("mix_logits"));
        inject = softmax(w.at("inject_logits"));
    }

    V linear(const S &name, const V &x, int rows=16, int expert=0) const {
        const auto &a = w.at(name);
        require(a.size() >= x.size()*rows*(expert+1));
        V y(rows);
        for (int i=0; i<rows; ++i) y[i] = dot(a.data()+(rows*expert+i)*x.size(),x);
        return y;
    }

    V experts(const S &prefix, const V &x, int count, int k, std::vector<int> &ids) const {
        V p = softmax(linear(prefix+"router.weight", x, count)), out(16);
        std::vector<int> order(count);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){ return p[a]>p[b]; });
        for (int j=0; j<k; ++j) {
            int e = order[j];
            ids.push_back(e);
            auto g = linear(prefix+"gate", x, 12, e);
            auto up = linear(prefix+"up", x, 12, e);
            for (int i=0; i<12; ++i) g[i] = silu(g[i])*up[i];
            add(out,linear(prefix+"down",g,16,e),p[e]);
        }
        return out;
    }

    V step(int token, bool set_goal, bool bypass) {
        require(token>=0 && token<17 && keys.size()<64);
        auto start = w.at("embed.weight").begin()+16*token;
        V x(start,start+16);
        if (set_goal) goal = linear("anchor.weight", x);
        auto q = linear("query.weight",x);
        keys.push_back(linear("key.weight",x));
        values.push_back(linear("value.weight",x));
        V scores, attended(16);
        for (const V &k : keys) scores.push_back(dot(q.data(),k)/4.f);
        V p = softmax(scores);
        for (size_t i=0; i<values.size(); ++i) add(attended,values[i],p[i]);
        std::array<V,4> streams{x,x,x,x};
        auto update = [&](const V &residual) {
            V hidden(16);
            for (int i=0; i<4; ++i) {
                add(streams[i],residual,inject[i]);
                add(hidden,streams[i],mix[i]);
            }
            return hidden;
        };
        auto hidden = update(linear("attn_out.weight",attended));
        auto routed = experts("native.",hidden,3,2,native_ids);
        auto shared = linear("shared.0.weight",hidden);
        for (float &v : shared) v = silu(v);
        add(routed,linear("shared.2.weight",shared));
        hidden = update(routed);
        if (!bypass) {
            if (!goal.empty()) add(hidden,goal);
            auto y = experts("cozymind.bank.",hidden,4,1,mind_ids);
            float scale = 1.f/(1.f+std::exp(-w.at("cozymind.residual_logit")[0]));
            for (float &v : y) v *= scale;
            hidden = update(y);
        }
        return linear("final.weight",hidden,17);
    }

    J run(const J &request) {
        keys.clear(); values.clear(); goal.clear(); native_ids.clear(); mind_ids.clear();
        if (request.at("cancel")) return {{"cancelled",true},{"steps",0}};
        auto ids = request.at("tokens").get<std::vector<int>>();
        int pos = request.at("position");
        require(!ids.empty() && ids.size()<=64 && pos>=-1 && pos<int(ids.size()));
        if (pos>=0) require(pos>0 && ids[pos-1]==15 && ids[pos]>=6 && ids[pos]<=10 &&
                            std::find(ids.begin()+pos+1,ids.end(),15)==ids.end());
        std::vector<V> logits;
        for (size_t i=0; i<ids.size(); ++i) logits.push_back(step(ids[i],int(i)==pos,request.at("bypass")));
        return {{"logits",logits},{"native",native_ids},{"mind",mind_ids}};
    }
};

int main(int argc, char **argv) {
    try {
        require(argc==2);
        Decoder model(argv[1]);
        S line;
        while (std::getline(std::cin,line)) {
            require(line.size()<=2048);
            std::cout << model.run(J::parse(line)).dump() << '\n';
        }
        return 0;
    } catch (const std::exception &) {
        std::cerr << "rejected unified toy artifact or input\n";
        return 1;
    }
}
