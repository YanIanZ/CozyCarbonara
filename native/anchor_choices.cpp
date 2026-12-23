// Fixed-choice Qwen4 baseline. Each synthetic prompt gets a new context.
#include <llama.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.lazy_mode = LLAMA_LAZY_MODE_ON;
    params.use_extra_bufts = false;
    auto *model = llama_model_load_from_file(argv[1],params);
    if (!model) return 2;
    const auto *v = llama_model_get_vocab(model);
    llama_token a, b;
    if (llama_vocab_n_tokens(v) != 248320 ||
        llama_tokenize(v,"A",1,&a,1,false,false)!=1 ||
        llama_tokenize(v,"B",1,&b,1,false,false)!=1 || a==b) return 3;
    auto cfg = llama_context_default_params();
    cfg.n_ctx = 2048;
    cfg.n_batch = cfg.n_ubatch = 128;
    cfg.n_threads = cfg.n_threads_batch = 4;
    cfg.offload_kqv = cfg.op_offload = false;
    cfg.type_k = cfg.type_v = GGML_TYPE_F16;
    std::string line;
    while (std::getline(std::cin,line)) {
        for (char &c : line) if (c=='\t') c='\n';
        std::vector<llama_token> tokens(128);
        int n = llama_tokenize(v,line.data(),line.size(),tokens.data(),tokens.size(),false,false);
        if (n<=0 || n>128) return 4;
        auto *ctx = llama_init_from_model(model,cfg);
        if (!ctx) return 5;
        auto *batch = llama_batch_ext_init(ctx);
        if (!batch) return 6;
        for (llama_pos pos=0; pos<n; ++pos) {
            const int i=llama_batch_ext_add_token(batch,0,tokens[pos]);
            if (i!=pos || !llama_batch_ext_set_pos(batch,i,&pos)) return 7;
        }
        if (!llama_batch_ext_set_output_logits(batch,n-1,true)) return 8;
        auto start=std::chrono::steady_clock::now();
        if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)) return 9;
        auto *z=llama_get_logits_ith(ctx,n-1);
        if (!z || !std::isfinite(z[a]) || !std::isfinite(z[b])) return 10;
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout << n << ' ' << a << ' ' << b << ' ' << (z[a]>=z[b]?"A":"B") << ' ' << seconds << std::endl;
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
}
