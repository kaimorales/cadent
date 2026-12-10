// Standalone ggml-metal verification batch-size profiler (B = 1..256 at 300-token KV prefix).
// Build:
//   BREW=$(brew --prefix llama.cpp)
//   clang++ -O3 -std=c++17 -I"$BREW/include" -I/opt/homebrew/include \
//     -L"$BREW/lib" -L/opt/homebrew/lib -Wl,-rpath,"$BREW/lib" -Wl,-rpath,/opt/homebrew/lib \
//     -lllama -lggml tools/profile_metal_256.cpp -o profile_metal_256
// Run:
//   ./profile_metal_256 models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

static void quiet_log(enum ggml_log_level, const char *, void *) {}

static double run_b(llama_context *ctx, llama_batch_ext *batch, int32_t base_pos, int32_t B) {
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, 0, base_pos, -1);
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < B; i++) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, 100 + (i % 50));
        llama_pos p = base_pos + i;
        llama_batch_ext_set_pos(batch, idx, &p);
        llama_batch_ext_set_output_logits(batch, idx, true);
    }
    auto t0 = std::chrono::steady_clock::now();
    llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_synchronize(ctx);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [runs=5]\n", argv[0]);
        return 1;
    }
    const int runs = argc > 2 ? atoi(argv[2]) : 5;
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[1]); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_outputs_max = 256;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = true; cp.op_offload = true; cp.no_perf = true;
    llama_context *ctx = llama_init_from_model(model, cp);
    llama_batch_ext *batch = llama_batch_ext_init(ctx);

    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < 300; i++) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, 100 + (i % 50));
        llama_pos p = i;
        llama_batch_ext_set_pos(batch, idx, &p);
        llama_batch_ext_set_output_logits(batch, idx, i == 299);
    }
    llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_synchronize(ctx);

    const int sizes[] = {1, 4, 8, 12, 16, 17, 24, 32, 48, 64, 96, 128, 160, 192, 256};
    printf("model,B,median_ms,min_ms,max_ms,eval_tok_s\n");
    for (int B : sizes) {
        for (int w = 0; w < 2; w++) run_b(ctx, batch, 300, B);
        std::vector<double> v;
        for (int r = 0; r < runs; r++) v.push_back(run_b(ctx, batch, 300, B));
        std::sort(v.begin(), v.end());
        double med = v[v.size() / 2];
        printf("%s,%d,%.3f,%.3f,%.3f,%.1f\n", argv[1], B, med, v.front(), v.back(), B / (med / 1000.0));
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
