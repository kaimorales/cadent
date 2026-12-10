// Standalone cross-engine contention microbenchmark:
// Measures Nemotron 0.6B CoreML encoder + Qwen2.5-1.5B llama.cpp Metal4 isolated & concurrent.
// Build:
//   BREW=$(brew --prefix llama.cpp)
//   clang++ -O3 -std=c++17 -ObjC++ -fobjc-arc -I"$BREW/include" -I/opt/homebrew/include \
//     -L"$BREW/lib" -L/opt/homebrew/lib -Wl,-rpath,"$BREW/lib" -Wl,-rpath,/opt/homebrew/lib \
//     -lllama -lggml -framework Foundation -framework CoreML tools/bench_contention.mm -o bench_contention
// Run:
//   ./bench_contention models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf models/nemotron-coreml-int8/encoder.mlmodelc

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include "llama.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[(size_t)((v.size() - 1) * p)];
}

struct AsrRunner {
    MLModel *enc = nil;
    MLDictionaryFeatureProvider *feat = nil;
    bool init(const char *enc_path, MLComputeUnits units) {
        @autoreleasepool {
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:enc_path]];
            MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = units;
            NSError *err = nil;
            enc = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            if (!enc || err) { fprintf(stderr, "CoreML load err: %s\n", err.localizedDescription.UTF8String); return false; }
            MLMultiArray *mel = [[MLMultiArray alloc] initWithShape:@[@1, @128, @17] dataType:MLMultiArrayDataTypeFloat32 error:nil];
            MLMultiArray *mel_len = [[MLMultiArray alloc] initWithShape:@[@1] dataType:MLMultiArrayDataTypeInt32 error:nil];
            ((int32_t *)mel_len.dataPointer)[0] = 17;
            MLMultiArray *pre = [[MLMultiArray alloc] initWithShape:@[@1, @128, @16] dataType:MLMultiArrayDataTypeFloat32 error:nil];
            MLMultiArray *cc = [[MLMultiArray alloc] initWithShape:@[@24, @1, @70, @1024] dataType:MLMultiArrayDataTypeFloat16 error:nil];
            MLMultiArray *ct = [[MLMultiArray alloc] initWithShape:@[@24, @1, @1024, @8] dataType:MLMultiArrayDataTypeFloat16 error:nil];
            MLMultiArray *cl = [[MLMultiArray alloc] initWithShape:@[@1] dataType:MLMultiArrayDataTypeInt32 error:nil];
            ((int32_t *)cl.dataPointer)[0] = 32;
            feat = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"audio_signal": mel, @"audio_length": mel_len, @"pre_cache": pre,
                @"cache_last_channel": cc, @"cache_last_time": ct, @"cache_last_channel_len": cl
            } error:&err];
            return feat != nil;
        }
    }
    double run_once() {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            NSError *err = nil;
            id<MLFeatureProvider> out = [enc predictionFromFeatures:feat error:&err];
            if (!out) { fprintf(stderr, "CoreML predict err: %s\n", err.localizedDescription.UTF8String); exit(1); }
            return ms_since(t0);
        }
    }
};

static void quiet_log(enum ggml_log_level, const char *, void *) {}

static double run_llm_batch(llama_context *ctx, llama_batch_ext *batch, int32_t base_pos, int32_t B) {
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
    return ms_since(t0);
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1] : "models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
    const char *enc_path   = argc > 2 ? argv[2] : "models/nemotron-coreml-int8/encoder.mlmodelc";

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", model_path); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_outputs_max = 128;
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
    for (int w = 0; w < 3; w++) { run_llm_batch(ctx, batch, 300, 16); run_llm_batch(ctx, batch, 300, 64); }

    const int N = 20;
    std::vector<double> iso16, iso64;
    for (int i = 0; i < N; i++) { iso16.push_back(run_llm_batch(ctx, batch, 300, 16)); iso64.push_back(run_llm_batch(ctx, batch, 300, 64)); }
    double base16 = pct(iso16, 0.5), base64 = pct(iso64, 0.5);

    printf("=== Cross-Engine Hardware Contention Ablation (Isolated + Concurrent Controls, N=%d trials) ===\n", N);
    printf("%-24s | %8s | %8s | %8s | %8s | %9s | %9s | %8s\n",
           "ASR Placement", "Iso ASR", "Con ASR", "ASR d%", "LLM B16", "B16 d%", "LLM B64", "B64 d%");
    printf("-----------------------------------------------------------------------------------------------------\n");
    printf("%-24s | %8s | %8s | %8s | %6.2fms | %9s | %6.2fms | %8s\n",
           "Isolated Metal LLM", "-", "-", "-", base16, "baseline", base64, "baseline");
    fflush(stdout);

    struct Mode { const char *name; MLComputeUnits units; };
    Mode modes[] = {
        {"CPUAndNeuralEngine", MLComputeUnitsCPUAndNeuralEngine},
        {"CoreML Default (All)", MLComputeUnitsAll},
        {"CPUAndGPU (Contend)", MLComputeUnitsCPUAndGPU},
        {"CPUOnly", MLComputeUnitsCPUOnly},
    };

    for (auto &m : modes) {
        AsrRunner asr;
        if (!asr.init(enc_path, m.units)) continue;
        for (int w = 0; w < 5; w++) asr.run_once();

        std::vector<double> iso_asr;
        for (int i = 0; i < N; i++) iso_asr.push_back(asr.run_once());
        double iso_a = pct(iso_asr, 0.5);

        std::atomic<bool> stop{false};
        std::vector<double> con_asr;
        std::thread thr([&]() {
            while (!stop.load()) con_asr.push_back(asr.run_once());
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        std::vector<double> c16, c64;
        for (int i = 0; i < N; i++) {
            c16.push_back(run_llm_batch(ctx, batch, 300, 16));
            c64.push_back(run_llm_batch(ctx, batch, 300, 64));
        }
        stop.store(true);
        thr.join();

        double con_a = pct(con_asr, 0.5), l16 = pct(c16, 0.5), l64 = pct(c64, 0.5);
        printf("%-24s | %6.2fms | %6.2fms | %+6.1f%% | %6.2fms | %+7.1f%% | %6.2fms | %+6.1f%%\n",
               m.name, iso_a, con_a, (con_a - iso_a) * 100.0 / iso_a,
               l16, (l16 - base16) * 100.0 / base16,
               l64, (l64 - base64) * 100.0 / base64);
        fflush(stdout);
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
