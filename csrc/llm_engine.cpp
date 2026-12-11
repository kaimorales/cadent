#include "llm_engine.h"
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <limits.h>
#endif

uint64_t ff_process_phys_footprint_bytes(void) {
#if defined(__APPLE__)
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        return (uint64_t)vm_info.phys_footprint;
    }
#endif
    return 0;
}

static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    auto dt = std::chrono::steady_clock::now() - t0;
    return std::chrono::duration<double, std::milli>(dt).count();
}

static void quiet_log_cb(enum ggml_log_level level, const char *text, void *user_data) {
    (void)user_data;
    if (level == GGML_LOG_LEVEL_ERROR && text && text[0] != '.') {
        fprintf(stderr, "[llama] %s", text);
    }
}

void ff_llm_global_init(void) {
    static std::atomic<bool> initialized{false};
    bool expected = false;
    if (initialized.compare_exchange_strong(expected, true)) {
        llama_log_set(quiet_log_cb, nullptr);
#if defined(__APPLE__)
        // If running from a bundled .app that ships ggml dynamic backend plugins
        // (.so) inside Contents/Frameworks, load them from the bundle before
        // llama_backend_init() so libggml never queries a build-host Cellar path.
        uint32_t exe_size = 0;
        _NSGetExecutablePath(nullptr, &exe_size);
        if (exe_size > 0) {
            std::string exe_buf(exe_size, '\0');
            if (_NSGetExecutablePath(&exe_buf[0], &exe_size) == 0) {
                char resolved[PATH_MAX];
                const char *real = realpath(exe_buf.c_str(), resolved);
                std::string exe_path = real ? std::string(real) : exe_buf;
                auto slash = exe_path.find_last_of('/');
                if (slash != std::string::npos) {
                    std::string fw_dir = exe_path.substr(0, slash) + "/../Frameworks";
                    struct stat st;
                    std::string probe = fw_dir + "/libggml-metal.so";
                    if (stat(probe.c_str(), &st) == 0) {
                        ggml_backend_load_all_from_path(fw_dir.c_str());
                    }
                }
            }
        }
#endif
        llama_backend_init();
    }
}

struct FFLlmEngine {
    llama_model *model = nullptr;
    const llama_vocab *vocab = nullptr;
    llama_context *ctx = nullptr;
    llama_batch_ext *batch = nullptr;
    int32_t n_vocab = 0;
    int32_t n_ctx = 2048;
    bool recurrent_or_hybrid = false;

    /* Pinned prefix state */
    std::string cached_system_prompt;
    int32_t cached_disable_thinking = 1;
    std::string prefix_str;
    std::string suffix_str;
    std::vector<llama_token> prefix_tokens;
    std::vector<llama_token> suffix_tokens;
    bool prefix_pinned = false;
    /* Saved state snapshot for recurrent/hybrid models when seq_rm is unsupported */
    std::vector<uint8_t> prefix_state_buf;

    /* Cross-modal co-execution state: exact prompt tokens currently in Metal KV cache
     * plus the pre-generated cleaned output draft from the previous streaming partial. */
    std::vector<llama_token> kv_prompt_tokens;
    std::string prior_raw_text;
    std::string prior_cleaned_text;
    std::vector<llama_token> prior_cleaned_tokens;
    bool prior_completed_eog = false;

    /* Cached terminal punctuation tokens for speculative end-of-utterance termination */
    llama_token period_tok = LLAMA_TOKEN_NULL;
    llama_token question_tok = LLAMA_TOKEN_NULL;
};

static std::vector<llama_token> tokenize_str(const llama_vocab *vocab,
                                             const std::string &s,
                                             bool add_special,
                                             bool parse_special) {
    if (s.empty()) return {};
    int32_t cap = (int32_t)s.size() + 32;
    std::vector<llama_token> out(cap);
    int32_t n = llama_tokenize(vocab, s.c_str(), (int32_t)s.size(),
                               out.data(), cap, add_special, parse_special);
    if (n < 0) {
        cap = -n + 16;
        out.resize(cap);
        n = llama_tokenize(vocab, s.c_str(), (int32_t)s.size(),
                           out.data(), cap, add_special, parse_special);
    }
    if (n < 0) return {};
    out.resize(n);
    return out;
}

static llama_token greedy_argmax(const float *logits, int32_t n_vocab) {
    if (!logits || n_vocab <= 0) return LLAMA_TOKEN_NULL;
#if defined(__aarch64__)
    /* 16-wide ARM64 NEON unrolled max-value scan (~8x faster than scalar IEEE loop),
     * then single fast pass to locate the exact index of the winning logit. */
    int32_t i = 0;
    float32x4_t m0 = vdupq_n_f32(-1e30f);
    float32x4_t m1 = m0, m2 = m0, m3 = m0;
    for (; i + 16 <= n_vocab; i += 16) {
        m0 = vmaxq_f32(m0, vld1q_f32(logits + i));
        m1 = vmaxq_f32(m1, vld1q_f32(logits + i + 4));
        m2 = vmaxq_f32(m2, vld1q_f32(logits + i + 8));
        m3 = vmaxq_f32(m3, vld1q_f32(logits + i + 12));
    }
    float32x4_t m01 = vmaxq_f32(m0, m1);
    float32x4_t m23 = vmaxq_f32(m2, m3);
    float best_val = vmaxvq_f32(vmaxq_f32(m01, m23));
    for (; i < n_vocab; i++) {
        if (logits[i] > best_val) best_val = logits[i];
    }
    /* Find first index achieving best_val using NEON equality check */
    float32x4_t vbest = vdupq_n_f32(best_val);
    int32_t j = 0;
    for (; j + 4 <= n_vocab; j += 4) {
        uint32x4_t eq = vceqq_f32(vld1q_f32(logits + j), vbest);
        if (vmaxvq_u32(eq) != 0) {
            for (int32_t k = 0; k < 4; k++) {
                if (logits[j + k] == best_val) return (llama_token)(j + k);
            }
        }
    }
    for (; j < n_vocab; j++) {
        if (logits[j] == best_val) return (llama_token)j;
    }
    return 0;
#else
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < n_vocab; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return (llama_token)best_id;
#endif
}

static inline llama_token sample_greedy_ith(FFLlmEngine *eng, int32_t i) {
    return greedy_argmax(llama_get_logits_ith(eng->ctx, i), eng->n_vocab);
}

/* Decode a contiguous slice of tokens starting at `pos_start`.
 * Exploits the Apple Silicon Metal4 `B=16 -> 17` 2.45x mul_mv/mul_mm_tensor cliff:
 * whenever 17 <= remaining <= 36, micro-batches in chunks of 16 tokens (~11ms vs ~27ms!).
 * Larger prompts (>36 tokens) use full ubatch for peak GEMM throughput. */
static int32_t decode_chunk(FFLlmEngine *eng,
                            const llama_token *tokens,
                            int32_t n_tokens,
                            int32_t pos_start,
                            bool last_logits_only,
                            int32_t *out_passes = nullptr) {
    if (n_tokens <= 0) return 0;
    const int32_t max_b = (int32_t)llama_n_batch(eng->ctx);
    int32_t offset = 0;
    int32_t passes = 0;
    while (offset < n_tokens) {
        int32_t rem = n_tokens - offset;
        int32_t chunk;
        if (!eng->recurrent_or_hybrid && rem >= 17 && rem <= 36) {
            chunk = 16; /* stay below the ggml-metal B=17 mul_mm_tensor cliff! */
        } else {
            chunk = std::min(max_b, rem);
        }
        llama_batch_ext_clear(eng->batch);
        for (int32_t i = 0; i < chunk; i++) {
            int32_t idx = llama_batch_ext_add_token(eng->batch, 0, tokens[offset + i]);
            if (idx < 0) return -1;
            llama_pos p = pos_start + offset + i;
            llama_batch_ext_set_pos(eng->batch, idx, &p);
            bool want_logits = last_logits_only
                ? (offset + i == n_tokens - 1)
                : true;
            llama_batch_ext_set_output_logits(eng->batch, idx, want_logits);
        }
        int32_t rc = llama_process(eng->ctx, LLAMA_PROCESS_TYPE_DECODE, eng->batch);
        if (rc != 0) return rc;
        passes++;
        offset += chunk;
    }
    if (out_passes) *out_passes += passes;
    return 0;
}

static std::string token_norm_piece(const llama_vocab *vocab, llama_token tok) {
    char buf[128];
    int32_t n = llama_token_to_piece(vocab, tok, buf, (int32_t)sizeof(buf), 0, false);
    if (n <= 0) return {};
    std::string out;
    out.reserve((size_t)n);
    for (int32_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)buf[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        out.push_back((char)c);
    }
    return out;
}

static bool is_punct_only(const std::string &s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) return false;
    }
    return true;
}

/* Obvious filled-pause tokens that the dictation cleaner almost always deletes.
 * Skipping them in speculative draft proposals raises acceptance rate without
 * ever altering exact greedy output! */
static bool is_obvious_filler_norm(const std::string &s) {
    return s == "um" || s == "uh" || s == "er" || s == "erm" || s == "hmm" || s == "umm" || s == "uhh";
}

/* Propose up to `spec_max` draft tokens by matching the tail of `generated`
 * against `raw_tokens` (the tokenized raw dictation input).
 *
 * Strategy:
 * 1. Exact token-ID n-gram match (3-gram -> 2-gram -> 1-gram) forward from raw_cursor.
 * 2. Case/space-normalized 1-gram fallback (resyncs immediately on sentence capitalization,
 *    e.g. "the" -> "The", on token 0 and after every period!).
 * 3. Punctuation-bridge lookahead: when the LLM inserts a comma/period/semicolon/colon,
 *    match the word *before* the punctuation and immediately draft the following raw words!
 *
 * Purely deterministic lookup: zero draft model, exact greedy verification guarantees
 * identical quality to standard greedy decoding! */
static bool looks_like_question(const std::string &raw) {
    size_t s = raw.find_first_not_of(" \t\r\n");
    if (s == std::string::npos) return false;
    if (!raw.empty() && raw.back() == '?') return true;
    std::string low;
    low.reserve(24);
    for (size_t i = s; i < raw.size() && low.size() < 24; i++) {
        unsigned char c = (unsigned char)raw[i];
        low.push_back((c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : (char)c);
    }
    static const char *const qstarts[] = {
        "can ", "could ", "would ", "will ", "should ", "did ", "do ", "does ",
        "is ", "are ", "was ", "were ", "have ", "has ", "had ",
        "what ", "when ", "where ", "who ", "why ", "how ", "hey ", nullptr
    };
    for (int i = 0; qstarts[i]; i++) {
        size_t len = strlen(qstarts[i]);
        if (low.compare(0, len, qstarts[i]) == 0) {
            if (strcmp(qstarts[i], "hey ") == 0) {
                return raw.find('?') != std::string::npos;
            }
            return true;
        }
    }
    return false;
}

static int32_t propose_draft_from_raw(const llama_vocab *vocab,
                                      const std::vector<llama_token> &raw_tokens,
                                      const std::vector<std::string> &raw_norm,
                                      const std::vector<llama_token> &generated,
                                      int32_t &raw_cursor,
                                      int32_t spec_max,
                                      llama_token *draft_out,
                                      bool *reached_raw_end) {
    if (reached_raw_end) *reached_raw_end = false;
    const int32_t m = (int32_t)raw_tokens.size();
    const int32_t g = (int32_t)generated.size();
    if (m < 2 || g == 0 || spec_max <= 0) return 0;

    auto emit_from = [&](int32_t next_idx) -> int32_t {
        int32_t take = 0;
        int32_t idx = next_idx;
        while (idx < m && take < spec_max) {
            if (is_obvious_filler_norm(raw_norm[idx])) {
                idx++;
                /* Also skip a trailing comma directly attached to a skipped filled pause ("um,") */
                if (idx < m && raw_norm[idx] == ",") {
                    idx++;
                }
                continue;
            }
            draft_out[take++] = raw_tokens[idx++];
        }
        raw_cursor = next_idx;
        if (reached_raw_end && idx >= m) {
            *reached_raw_end = true;
        }
        return take;
    };

    /* 1. Exact token-ID n-gram match (3 -> 2 -> 1), searching forward from raw_cursor first */
    const int32_t max_n = std::min(3, g);
    for (int32_t n = max_n; n >= 1; n--) {
        auto search_range = [&](int32_t lo, int32_t hi) -> int32_t {
            for (int32_t i = lo; i <= hi - n; i++) {
                bool match = true;
                for (int32_t j = 0; j < n; j++) {
                    if (raw_tokens[i + j] != generated[g - n + j]) {
                        match = false;
                        break;
                    }
                }
                if (match && i + n < m) {
                    return i + n;
                }
            }
            return -1;
        };

        int32_t start = std::max(0, raw_cursor - n);
        int32_t next_idx = search_range(start, m);
        if (next_idx < 0 && start > 0) {
            next_idx = search_range(0, std::min(m, start + n));
        }
        if (next_idx >= 0) {
            return emit_from(next_idx);
        }
    }

    /* 2. Case/space-normalized fallback + punctuation-bridge lookahead */
    std::string last_norm = token_norm_piece(vocab, generated[g - 1]);
    std::string query = last_norm;
    bool bridged_punct = false;
    if (is_punct_only(last_norm) && g >= 2) {
        query = token_norm_piece(vocab, generated[g - 2]);
        bridged_punct = true;
    }
    if (!query.empty() && !is_punct_only(query)) {
        auto search_norm = [&](int32_t lo, int32_t hi) -> int32_t {
            for (int32_t i = lo; i < hi; i++) {
                if (raw_norm[i] == query && i + 1 < m) {
                    int32_t nxt = i + 1;
                    /* If we bridged a comma/period and raw also has punctuation right after, skip it */
                    if (bridged_punct && nxt + 1 < m && is_punct_only(raw_norm[nxt])) {
                        nxt++;
                    }
                    return nxt;
                }
            }
            return -1;
        };
        int32_t start = std::max(0, raw_cursor - 2);
        int32_t next_idx = search_norm(start, m);
        if (next_idx < 0 && start > 0) {
            next_idx = search_norm(0, std::min(m, start + 2));
        }
        if (next_idx >= 0) {
            return emit_from(next_idx);
        }
    }

    /* 3. Detect if generation has already reached the last content token of raw_tokens */
    if (reached_raw_end && !last_norm.empty() && !is_punct_only(last_norm)) {
        int32_t tail_idx = m - 1;
        while (tail_idx > 0 && is_punct_only(raw_norm[tail_idx])) tail_idx--;
        if (tail_idx >= 0 && raw_norm[tail_idx] == last_norm) {
            *reached_raw_end = true;
        }
    }

    return 0;
}

static bool build_chat_parts(FFLlmEngine *eng,
                             const std::string &system_prompt,
                             int32_t disable_thinking) {
    const char *sentinel = "__FF_INPUT_SENTINEL__";
    std::string user_msg = std::string("Clean this dictation:\n") + sentinel;

    const char *tmpl = llama_model_chat_template(eng->model, nullptr);
    std::string rendered;

    if (tmpl && tmpl[0]) {
        llama_chat_message msgs[2] = {
            {"system", system_prompt.c_str()},
            {"user", user_msg.c_str()},
        };
        int32_t cap = (int32_t)(system_prompt.size() + user_msg.size()) * 2 + 512;
        std::vector<char> buf(cap);
        int32_t n = llama_chat_apply_template(tmpl, msgs, 2, true, buf.data(), cap);
        if (n > cap) {
            buf.resize(n + 16);
            n = llama_chat_apply_template(tmpl, msgs, 2, true, buf.data(), (int32_t)buf.size());
        }
        if (n > 0) {
            rendered.assign(buf.data(), (size_t)n);
        }
    }

    /* Fallback ChatML template if model has no built-in template recognized by llama_chat_apply_template */
    if (rendered.empty() || rendered.find(sentinel) == std::string::npos) {
        rendered = "<|im_start|>system\n" + system_prompt +
                   "<|im_end|>\n<|im_start|>user\n" + user_msg +
                   "<|im_end|>\n<|im_start|>assistant\n";
    }

    size_t pos = rendered.find(sentinel);
    if (pos == std::string::npos) return false;

    eng->prefix_str = rendered.substr(0, pos);
    eng->suffix_str = rendered.substr(pos + strlen(sentinel));

    /* For Qwen3 / Qwen3.5 thinking models: prefill empty think block so thinking costs 0 tokens! */
    if (disable_thinking) {
        /* Detect if model template mentions <think> or if vocab contains <think> special token */
        bool has_think = (tmpl && strstr(tmpl, "<think>") != nullptr);
        if (!has_think) {
            auto think_toks = tokenize_str(eng->vocab, "<think>", false, true);
            if (think_toks.size() == 1 &&
                llama_vocab_is_control(eng->vocab, think_toks[0])) {
                has_think = true;
            }
        }
        if (has_think && eng->suffix_str.find("<think>") == std::string::npos) {
            eng->suffix_str += "<think>\n\n</think>\n\n";
        }
    }

    eng->prefix_tokens = tokenize_str(eng->vocab, eng->prefix_str, true, true);
    eng->suffix_tokens = tokenize_str(eng->vocab, eng->suffix_str, false, true);
    return !eng->prefix_tokens.empty();
}

FFLlmEngine *ff_llm_create(const char *model_path,
                           int32_t n_ctx,
                           int32_t n_threads,
                           int32_t use_mlock) {
    if (!model_path || !model_path[0]) return nullptr;
    ff_llm_global_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = -1; /* offload every layer to Apple Metal GPU */
    mparams.load_mode = use_mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;

    llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) return nullptr;

    FFLlmEngine *eng = new FFLlmEngine();
    eng->model = model;
    eng->vocab = llama_model_get_vocab(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)(n_ctx > 256 ? n_ctx : 2048);
    cparams.n_batch = 1024;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.n_outputs_max = 256; /* supports Single-Pass Fused Prefill-Verification (SPFV) up to B=256 */
    cparams.n_threads = n_threads > 0 ? n_threads : 4;
    cparams.n_threads_batch = n_threads > 0 ? n_threads : 4;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.offload_kqv = true;
    cparams.op_offload = true;
    cparams.no_perf = true;
    cparams.n_rs_seq = 2;

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        delete eng;
        return nullptr;
    }

    eng->ctx = ctx;
    eng->batch = llama_batch_ext_init(ctx);
    eng->n_vocab = llama_vocab_n_tokens(eng->vocab);
    eng->n_ctx = (int32_t)llama_n_ctx(ctx);
    eng->recurrent_or_hybrid = llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
    {
        auto pt = tokenize_str(eng->vocab, ".", false, false);
        if (pt.size() == 1) eng->period_tok = pt[0];
        auto qt = tokenize_str(eng->vocab, "?", false, false);
        if (qt.size() == 1) eng->question_tok = qt[0];
    }
    return eng;
}

void ff_llm_destroy(FFLlmEngine *eng) {
    if (!eng) return;
    if (eng->batch) llama_batch_ext_free(eng->batch);
    if (eng->ctx) llama_free(eng->ctx);
    if (eng->model) llama_model_free(eng->model);
    delete eng;
}

uint64_t ff_llm_model_size_bytes(FFLlmEngine *eng) {
    return (eng && eng->model) ? llama_model_size(eng->model) : 0;
}

uint64_t ff_llm_model_params(FFLlmEngine *eng) {
    return (eng && eng->model) ? llama_model_n_params(eng->model) : 0;
}

int32_t ff_llm_is_recurrent_or_hybrid(FFLlmEngine *eng) {
    return (eng && eng->recurrent_or_hybrid) ? 1 : 0;
}

int32_t ff_llm_pin_system_prompt(FFLlmEngine *eng,
                                 const char *system_prompt,
                                 int32_t disable_thinking) {
    if (!eng || !system_prompt) return -1;
    eng->cached_system_prompt = system_prompt;
    eng->cached_disable_thinking = disable_thinking;
    eng->prefix_pinned = false;
    eng->prefix_state_buf.clear();

    if (!build_chat_parts(eng, eng->cached_system_prompt, disable_thinking)) {
        return -1;
    }

    llama_memory_t mem = llama_get_memory(eng->ctx);
    llama_memory_clear(mem, true);

    /* Prefill the static system prompt prefix once into Metal KV cache. */
    int32_t rc = decode_chunk(eng, eng->prefix_tokens.data(),
                              (int32_t)eng->prefix_tokens.size(), 0, true);
    if (rc != 0) return -2;

    if (eng->recurrent_or_hybrid) {
        size_t sz = llama_state_seq_get_size(eng->ctx, 0);
        if (sz > 0) {
            eng->prefix_state_buf.resize(sz);
            size_t got = llama_state_seq_get_data(eng->ctx, eng->prefix_state_buf.data(), sz, 0);
            if (got == 0) eng->prefix_state_buf.clear();
        }
    }

    eng->prefix_pinned = true;
    eng->kv_prompt_tokens = eng->prefix_tokens;
    eng->prior_raw_text.clear();
    eng->prior_cleaned_text.clear();
    eng->prior_cleaned_tokens.clear();
    eng->prior_completed_eog = false;
    return (int32_t)eng->prefix_tokens.size();
}

void ff_llm_reset_prior(FFLlmEngine *eng) {
    if (!eng) return;
    eng->prior_raw_text.clear();
    eng->prior_cleaned_text.clear();
    eng->prior_cleaned_tokens.clear();
    eng->prior_completed_eog = false;
}

static FFLlmResult rewrite_impl(FFLlmEngine *eng,
                                const char *raw_text,
                                const char *context_prefix,
                                int32_t max_tokens,
                                int32_t use_kv_cache,
                                int32_t spec_draft_max,
                                int32_t use_lcp_prompt_kv,
                                int32_t draft_mode,
                                int32_t fuse_prefill,
                                int32_t allow_exact_hit,
                                const volatile int32_t *abort_flag);

FFLlmResult ff_llm_rewrite(FFLlmEngine *eng,
                           const char *raw_text,
                           int32_t max_tokens,
                           int32_t use_kv_cache,
                           int32_t spec_draft_max) {
    return rewrite_impl(eng, raw_text, nullptr, max_tokens, use_kv_cache, spec_draft_max,
                        0, 0, 0, 0, nullptr);
}

FFLlmResult ff_llm_rewrite_coexec(FFLlmEngine *eng,
                                  const char *raw_text,
                                  int32_t max_tokens,
                                  int32_t use_kv_cache,
                                  int32_t spec_draft_max,
                                  int32_t use_prior_coexec) {
    return rewrite_impl(eng, raw_text, nullptr, max_tokens, use_kv_cache, spec_draft_max,
                        use_prior_coexec,
                        use_prior_coexec ? 2 : 0,
                        use_prior_coexec ? 1 : 0,
                        use_prior_coexec ? 1 : 0,
                        nullptr);
}

FFLlmResult ff_llm_rewrite_coexec_ex(FFLlmEngine *eng,
                                     const char *raw_text,
                                     const char *context_prefix,
                                     int32_t max_tokens,
                                     int32_t use_kv_cache,
                                     int32_t spec_draft_max,
                                     int32_t use_prior_coexec,
                                     const volatile int32_t *abort_flag) {
    return rewrite_impl(eng, raw_text, context_prefix, max_tokens, use_kv_cache, spec_draft_max,
                        use_prior_coexec,
                        use_prior_coexec ? 2 : 0,
                        use_prior_coexec ? 1 : 0,
                        use_prior_coexec ? 1 : 0,
                        abort_flag);
}

FFLlmResult ff_llm_rewrite_ablation(FFLlmEngine *eng,
                                    const char *raw_text,
                                    int32_t max_tokens,
                                    int32_t use_kv_cache,
                                    int32_t spec_draft_max,
                                    int32_t use_lcp_prompt_kv,
                                    int32_t draft_mode,
                                    int32_t fuse_prefill,
                                    int32_t allow_exact_hit) {
    return rewrite_impl(eng, raw_text, nullptr, max_tokens, use_kv_cache, spec_draft_max,
                        use_lcp_prompt_kv, draft_mode, fuse_prefill, allow_exact_hit, nullptr);
}

static inline bool is_aborted(const volatile int32_t *abort_flag) {
    return abort_flag && __atomic_load_n(abort_flag, __ATOMIC_RELAXED) != 0;
}

static FFLlmResult rewrite_impl(FFLlmEngine *eng,
                                const char *raw_text,
                                const char *context_prefix,
                                int32_t max_tokens,
                                int32_t use_kv_cache,
                                int32_t spec_draft_max,
                                int32_t use_lcp_prompt_kv,
                                int32_t draft_mode,
                                int32_t fuse_prefill,
                                int32_t allow_exact_hit,
                                const volatile int32_t *abort_flag) {
    FFLlmResult res;
    memset(&res, 0, sizeof(res));
    if (!eng || !raw_text) {
        res.error = strdup("invalid engine or input");
        return res;
    }

    auto t_total = std::chrono::steady_clock::now();
    std::string raw_str(raw_text);
    std::string ctx_str = (context_prefix && context_prefix[0]) ? std::string(context_prefix) : std::string();
    std::string cache_key = ctx_str.empty() ? raw_str : (ctx_str + "\x1f" + raw_str);

    /* Fast preemption before doing any Metal work if key-up CleanSync already arrived */
    if (is_aborted(abort_flag)) {
        res.text = strdup("");
        res.total_ms = elapsed_ms(t_total);
        res.ok = 1;
        return res;
    }

    /* Case 1: Exact Anticipatory Cache Hit (valid iff prior_cleaned_text was a completed EOS
     * greedy decode of the identical prompt under the same model/settings/tie rule AND fits
     * within the caller's current token budget). */
    const int32_t req_limit = max_tokens > 0 ? max_tokens : 256;
    if (allow_exact_hit && eng->prior_completed_eog && !eng->prior_raw_text.empty() &&
        eng->prior_raw_text == cache_key &&
        (int32_t)eng->prior_cleaned_tokens.size() <= req_limit) {
        res.text = strdup(eng->prior_cleaned_text.c_str());
        res.cached_prefix_tokens = (int32_t)eng->kv_prompt_tokens.size();
        res.generated_tokens = (int32_t)eng->prior_cleaned_tokens.size();
        res.total_ms = elapsed_ms(t_total);
        res.ok = 1;
        return res;
    }

    llama_memory_t mem = llama_get_memory(eng->ctx);

    if (!eng->prefix_pinned && !eng->cached_system_prompt.empty()) {
        ff_llm_pin_system_prompt(eng, eng->cached_system_prompt.c_str(),
                                 eng->cached_disable_thinking);
    }

    /* Optional dynamic screen/app context line placed cleanly after pinned system prefix */
    std::vector<llama_token> ctx_tokens;
    if (!ctx_str.empty()) {
        ctx_tokens = tokenize_str(eng->vocab, ctx_str, false, false);
    }

    /* Tokenize user dictation text + precompute normalized pieces for fast resync */
    std::vector<llama_token> raw_tokens = tokenize_str(eng->vocab, raw_str, false, false);
    std::vector<std::string> raw_norm;
    raw_norm.reserve(raw_tokens.size());
    for (llama_token tok : raw_tokens) {
        raw_norm.push_back(token_norm_piece(eng->vocab, tok));
    }

    /* Full prompt token sequence = prefix_tokens + ctx_tokens + raw_tokens + suffix_tokens */
    std::vector<llama_token> full_prompt;
    full_prompt.reserve(eng->prefix_tokens.size() + ctx_tokens.size() + raw_tokens.size() + eng->suffix_tokens.size());
    full_prompt.insert(full_prompt.end(), eng->prefix_tokens.begin(), eng->prefix_tokens.end());
    full_prompt.insert(full_prompt.end(), ctx_tokens.begin(), ctx_tokens.end());
    full_prompt.insert(full_prompt.end(), raw_tokens.begin(), raw_tokens.end());
    full_prompt.insert(full_prompt.end(), eng->suffix_tokens.begin(), eng->suffix_tokens.end());

    const int32_t n_prefix = (int32_t)eng->prefix_tokens.size();
    const int32_t n_full = (int32_t)full_prompt.size();
    int32_t pos = 0;

    /* Guard context budget upfront so SPFV knows exact generation room */
    int32_t limit = max_tokens > 0 ? max_tokens : 256;
    int32_t room = eng->n_ctx - n_full - 32;
    if (room < 1) {
        res.error = strdup("prompt exceeded context window");
        return res;
    }
    if (limit > room) limit = room;

    const llama_token term_tok = (looks_like_question(raw_str) && eng->question_tok != LLAMA_TOKEN_NULL)
        ? eng->question_tok
        : eng->period_tok;

    /* Construct output-space draft according to draft_mode:
     *   0 = Raw transcript tokens (Prompt Lookup baseline)
     *   1 = Prior cleaned output verbatim (PredGen-style: no boundary trim, no tail stitching)
     *   2 = Trimmed prior cleaned output + stitched raw tail + predicted terminal punct (Cadent) */
    std::vector<llama_token> fused_draft;
    if (!eng->recurrent_or_hybrid) {
        if (draft_mode == 0) {
            if (fuse_prefill && spec_draft_max > 0 && !raw_tokens.empty()) {
                int32_t take = std::min<int32_t>({(int32_t)raw_tokens.size(), limit, spec_draft_max, 15});
                fused_draft.assign(raw_tokens.begin(), raw_tokens.begin() + take);
            }
        } else if (draft_mode == 1) {
            if (!eng->prior_cleaned_tokens.empty() && !eng->prior_raw_text.empty()) {
                size_t cmp_len = std::min<size_t>(12, std::min(eng->prior_raw_text.size(), cache_key.size()));
                if (cmp_len >= 4 && cache_key.compare(0, cmp_len, eng->prior_raw_text, 0, cmp_len) == 0) {
                    fused_draft = eng->prior_cleaned_tokens;
                    if ((int32_t)fused_draft.size() > limit) {
                        fused_draft.resize((size_t)limit);
                    }
                }
            }
        } else if (draft_mode == 2) {
            if (!eng->prior_cleaned_tokens.empty() && !eng->prior_raw_text.empty()) {
                size_t cmp_len = std::min<size_t>(12, std::min(eng->prior_raw_text.size(), cache_key.size()));
                if (cmp_len >= 4 && cache_key.compare(0, cmp_len, eng->prior_raw_text, 0, cmp_len) == 0) {
                    fused_draft = eng->prior_cleaned_tokens;
                    while (!fused_draft.empty()) {
                        std::string p = token_norm_piece(eng->vocab, fused_draft.back());
                        if (is_punct_only(p) || p.empty()) {
                            fused_draft.pop_back();
                        } else {
                            break;
                        }
                    }
                    if (fused_draft.size() > 3) {
                        fused_draft.pop_back();
                    }
                    /* Seamlessly stitch newly spoken delta raw tokens onto the prior cleaned output */
                    int32_t max_extra = std::min<int32_t>(64, std::max<int32_t>(0, limit - (int32_t)fused_draft.size()));
                    if (!fused_draft.empty() && max_extra > 0) {
                        llama_token extra_buf[64];
                        int32_t tmp_cursor = std::max<int32_t>(0, (int32_t)fused_draft.size() - 4);
                        bool reached_end = false;
                        int32_t extra = propose_draft_from_raw(
                            eng->vocab, raw_tokens, raw_norm, fused_draft,
                            tmp_cursor, max_extra, extra_buf, &reached_end);
                        if (extra > 0) {
                            fused_draft.insert(fused_draft.end(), extra_buf, extra_buf + extra);
                        }
                        if (reached_end && (int32_t)fused_draft.size() < limit && term_tok != LLAMA_TOKEN_NULL) {
                            std::string ln = token_norm_piece(eng->vocab, fused_draft.back());
                            if (!ln.empty() && !is_punct_only(ln)) {
                                fused_draft.push_back(term_tok);
                            }
                        }
                    }
                }
            }
        }
    }

    /* Recurrent/hybrid models cannot partially rollback arbitrary speculative tails cleanly */
    const int32_t eff_spec_max = eng->recurrent_or_hybrid
        ? 0
        : std::min(spec_draft_max, 255);

    auto t_prefill = std::chrono::steady_clock::now();
    bool reused_prefix = false;

    if (use_kv_cache && eng->prefix_pinned) {
        if (!eng->recurrent_or_hybrid) {
            /* Compute Longest Common Prefix (LCP) capped strictly to n_full - 1 so delta_p >= 1
             * always produces a valid logit at index delta_p - 1 (even on shortened transcripts). */
            int32_t max_lcp = use_lcp_prompt_kv
                ? std::min((int32_t)eng->kv_prompt_tokens.size(), n_full - 1)
                : std::min(n_prefix, std::min((int32_t)eng->kv_prompt_tokens.size(), n_full - 1));
            int32_t lcp = 0;
            while (lcp < max_lcp && eng->kv_prompt_tokens[lcp] == full_prompt[lcp]) {
                lcp++;
            }
            if (lcp > 0 && llama_memory_seq_rm(mem, 0, lcp, -1)) {
                reused_prefix = true;
                pos = lcp;
            }
        } else if (!eng->prefix_state_buf.empty()) {
            llama_memory_clear(mem, true);
            size_t restored = llama_state_seq_set_data(
                eng->ctx, eng->prefix_state_buf.data(), eng->prefix_state_buf.size(), 0);
            if (restored > 0) {
                reused_prefix = true;
                pos = n_prefix;
            }
        }
    }

    std::vector<llama_token> generated;
    generated.reserve((size_t)limit);
    llama_token cur = LLAMA_TOKEN_NULL;
    int32_t raw_cursor = 0;
    bool on_prior_track = false;
    bool spfv_finished = false;
    bool completed_real_eog = false;

    const int32_t delta_p = n_full - pos;
    const int32_t max_b = std::min<int32_t>((int32_t)llama_n_batch(eng->ctx), 256);
    int32_t d_fused = 0;
    const bool can_spfv = fuse_prefill && reused_prefix && !eng->recurrent_or_hybrid &&
                          eff_spec_max > 0 && !fused_draft.empty() &&
                          delta_p >= 1 && delta_p < max_b;
    if (can_spfv) {
        /* Strictly enforce total fused batch B = delta_p + d_fused <= 256 (and logits <= 256).
         * For delta_p <= 15, dodge the B = 17..32 mul_mm_tensor dead zone by capping at B=16.
         * For delta_p >= 16, fusing directly into a single pass avoids 2-pass prefill + verify! */
        int32_t max_d = std::min<int32_t>({
            (int32_t)fused_draft.size(),
            limit,
            255,
            max_b - delta_p
        });
        int32_t total_n = delta_p + max_d;
        d_fused = max_d;
        if (delta_p <= 15 && total_n >= 17 && total_n <= 32) {
            d_fused = 16 - delta_p;
        }
    }

    if (can_spfv && d_fused > 0) {
        res.cached_prefix_tokens = pos;
        res.prompt_tokens = delta_p;
        res.draft_proposed += d_fused;

        llama_batch_ext_clear(eng->batch);
        for (int32_t i = 0; i < delta_p; i++) {
            int32_t idx = llama_batch_ext_add_token(eng->batch, 0, full_prompt[pos + i]);
            if (idx < 0) {
                res.error = strdup("batch overflow during SPFV prompt");
                return res;
            }
            llama_pos p = pos + i;
            llama_batch_ext_set_pos(eng->batch, idx, &p);
            llama_batch_ext_set_output_logits(eng->batch, idx, i == delta_p - 1);
        }
        for (int32_t k = 0; k < d_fused; k++) {
            int32_t idx = llama_batch_ext_add_token(eng->batch, 0, fused_draft[k]);
            if (idx < 0) {
                res.error = strdup("batch overflow during SPFV draft");
                return res;
            }
            llama_pos p = n_full + k;
            llama_batch_ext_set_pos(eng->batch, idx, &p);
            llama_batch_ext_set_output_logits(eng->batch, idx, true);
        }

        int32_t rc = llama_process(eng->ctx, LLAMA_PROCESS_TYPE_DECODE, eng->batch);
        if (rc != 0) {
            eng->kv_prompt_tokens.clear();
            res.error = strdup("SPFV fused forward pass failed");
            return res;
        }
        llama_synchronize(eng->ctx);
        res.forward_passes += 1;

        /* Exact causal greedy verification across all d_fused + 1 logit rows */
        int32_t n_accepted = 0;
        llama_token next_tok = LLAMA_TOKEN_NULL;
        bool hit_eog = false;
        for (int32_t k = 0; k <= d_fused; k++) {
            llama_token pred = sample_greedy_ith(eng, delta_p - 1 + k);
            if (k < d_fused && pred == fused_draft[k]) {
                if (llama_vocab_is_eog(eng->vocab, pred)) {
                    hit_eog = true;
                    completed_real_eog = true;
                    break;
                }
                generated.push_back(pred);
                n_accepted++;
                raw_cursor++;
                if ((int32_t)generated.size() >= limit) {
                    hit_eog = true;
                    break;
                }
            } else {
                next_tok = pred;
                break;
            }
        }
        res.draft_accepted += n_accepted;

        if (n_accepted < d_fused) {
            llama_memory_seq_rm(mem, 0, n_full + n_accepted, -1);
        }
        pos = n_full + n_accepted;
        res.prefill_ms = elapsed_ms(t_prefill);

        if (hit_eog || next_tok == LLAMA_TOKEN_NULL || llama_vocab_is_eog(eng->vocab, next_tok)) {
            spfv_finished = true;
            if (next_tok != LLAMA_TOKEN_NULL && llama_vocab_is_eog(eng->vocab, next_tok)) {
                completed_real_eog = true;
            }
        } else {
            generated.push_back(next_tok);
            cur = next_tok;
            on_prior_track = (draft_mode >= 1) &&
                             (n_accepted == d_fused) &&
                             (generated.size() < fused_draft.size()) &&
                             (generated.back() == fused_draft[generated.size() - 1]);
        }
    } else {
        if (reused_prefix) {
            res.cached_prefix_tokens = pos;
            res.prompt_tokens = delta_p;
            int32_t rc = decode_chunk(eng, full_prompt.data() + pos, delta_p, pos, true,
                                      &res.forward_passes);
            if (rc != 0) {
                eng->kv_prompt_tokens.clear();
                res.error = strdup("prefill delta failed");
                return res;
            }
            llama_synchronize(eng->ctx);
            pos = n_full;
        } else {
            if (!eng->recurrent_or_hybrid || eng->prefix_state_buf.empty()) {
                eng->prefix_pinned = false;
            }
            llama_memory_clear(mem, true);
            res.prompt_tokens = n_full;
            int32_t rc = decode_chunk(eng, full_prompt.data(), n_full, 0, true,
                                      &res.forward_passes);
            if (rc != 0) {
                eng->kv_prompt_tokens.clear();
                res.error = strdup("full prefill failed");
                return res;
            }
            llama_synchronize(eng->ctx);
            pos = n_full;
            if (!eng->recurrent_or_hybrid) {
                eng->prefix_pinned = true;
            }
        }
        res.prefill_ms = elapsed_ms(t_prefill);

        /* Sample first token from the last prompt logit (ARM64 NEON SIMD argmax) */
        cur = sample_greedy_ith(eng, -1);
        on_prior_track = (draft_mode >= 1) && !fused_draft.empty() && (cur == fused_draft[0]);
        if (cur == LLAMA_TOKEN_NULL || llama_vocab_is_eog(eng->vocab, cur)) {
            spfv_finished = true;
            if (cur != LLAMA_TOKEN_NULL && llama_vocab_is_eog(eng->vocab, cur)) {
                completed_real_eog = true;
            }
        } else {
            generated.push_back(cur);
        }
    }
    eng->kv_prompt_tokens = full_prompt;

    bool was_aborted = false;
    auto t_decode = std::chrono::steady_clock::now();
    if (!spfv_finished) {
        llama_token draft[255];
        while ((int32_t)generated.size() < limit) {
            if (is_aborted(abort_flag)) {
                was_aborted = true;
                break;
            }
            int32_t d = 0;
            if (eff_spec_max > 0) {
                int32_t rem = limit - (int32_t)generated.size();
                int32_t active_cap = 0;
                bool reached_end = false;

                /* Tri-Regime Hardware-Optimal Metal4 Speculative Scheduler:
                 * - Regime 3 (Super-Burst, B <= 256): when >= 33 high-confidence pre-cleaned
                 *   tokens remain, verify the ENTIRE remainder in ONE flat mul_mm_tensor pass!
                 * - Regime 2 (Vectorized Burst, B <= 16): for < 33 pre-cleaned tokens,
                 *   stay strictly <= 16 (~1,220 tok/s, avoiding the B=17 2.45x cliff!).
                 * - Regime 1 (Raw-Token Fallback, B = 8): for uncleaned tail tokens (draft=7). */
                if (on_prior_track && generated.size() < fused_draft.size()) {
                    size_t avail = fused_draft.size() - generated.size();
                    /* Avoid the B in [17, 32] dead zone even when remaining budget rem in [16, 31] */
                    active_cap = (avail >= 33 && rem >= 32)
                        ? std::min(255, rem)
                        : std::min(15, rem);
                    int32_t take_prior = std::min(active_cap, (int32_t)avail);
                    for (int32_t k = 0; k < take_prior; k++) {
                        draft[k] = fused_draft[generated.size() + (size_t)k];
                    }
                    d = take_prior;
                    if (draft_mode == 2 && d < active_cap) {
                        std::vector<llama_token> virtual_gen = generated;
                        virtual_gen.insert(virtual_gen.end(), draft, draft + d);
                        int32_t tmp_cursor = raw_cursor;
                        int32_t extra = propose_draft_from_raw(
                            eng->vocab, raw_tokens, raw_norm, virtual_gen,
                            tmp_cursor, active_cap - d, draft + d, &reached_end);
                        d += extra;
                    }
                } else {
                    active_cap = std::min(eff_spec_max, rem);
                    d = propose_draft_from_raw(
                        eng->vocab, raw_tokens, raw_norm, generated,
                        raw_cursor, active_cap, draft, &reached_end);
                }

                if (reached_end && d < active_cap && term_tok != LLAMA_TOKEN_NULL) {
                    llama_token last_t = (d > 0) ? draft[d - 1] : generated.back();
                    std::string ln = token_norm_piece(eng->vocab, last_t);
                    if (!ln.empty() && !is_punct_only(ln)) {
                        draft[d++] = term_tok;
                    }
                }
                res.draft_proposed += d;
            }

            /* Single Metal forward pass verifying [cur, draft[0..d-1]] */
            llama_batch_ext_clear(eng->batch);
            for (int32_t k = 0; k <= d; k++) {
                llama_token tok = (k == 0) ? cur : draft[k - 1];
                int32_t idx = llama_batch_ext_add_token(eng->batch, 0, tok);
                if (idx < 0) {
                    res.error = strdup("batch overflow during decode");
                    return res;
                }
                llama_pos p = pos + k;
                llama_batch_ext_set_pos(eng->batch, idx, &p);
                llama_batch_ext_set_output_logits(eng->batch, idx, true);
            }
            int32_t rc = llama_process(eng->ctx, LLAMA_PROCESS_TYPE_DECODE, eng->batch);
            if (rc != 0) {
                eng->kv_prompt_tokens.clear();
                res.error = strdup("llama_process failed during decode");
                return res;
            }
            llama_synchronize(eng->ctx);
            res.forward_passes += 1;

            /* Exact greedy verification against all d+1 logit rows */
            int32_t n_accepted = 0;
            llama_token next_tok = LLAMA_TOKEN_NULL;
            bool hit_eog = false;

            for (int32_t k = 0; k <= d; k++) {
                llama_token pred = sample_greedy_ith(eng, k);
                if (k < d && pred == draft[k]) {
                    if (llama_vocab_is_eog(eng->vocab, pred)) {
                        hit_eog = true;
                        completed_real_eog = true;
                        break;
                    }
                    generated.push_back(pred);
                    n_accepted++;
                    raw_cursor++;
                    if ((int32_t)generated.size() >= limit) {
                        hit_eog = true;
                        break;
                    }
                } else {
                    next_tok = pred;
                    break;
                }
            }
            res.draft_accepted += n_accepted;

            /* Evict rejected speculative draft tokens from KV cache */
            if (n_accepted < d) {
                llama_memory_seq_rm(mem, 0, pos + 1 + n_accepted, -1);
            }
            pos += 1 + n_accepted;

            if (hit_eog || next_tok == LLAMA_TOKEN_NULL || llama_vocab_is_eog(eng->vocab, next_tok)) {
                spfv_finished = true;
                if (next_tok != LLAMA_TOKEN_NULL && llama_vocab_is_eog(eng->vocab, next_tok)) {
                    completed_real_eog = true;
                }
                break;
            }
            generated.push_back(next_tok);
            cur = next_tok;

            /* Stay on prior output track only while exact prefix matches */
            if (on_prior_track) {
                if (generated.size() >= fused_draft.size() ||
                    generated.back() != fused_draft[generated.size() - 1]) {
                    on_prior_track = false;
                }
            }
        }
    }
    res.decode_ms = elapsed_ms(t_decode);

    /* Detokenize cleanly */
    std::string out_text;
    out_text.reserve(raw_str.size() + 64);
    char piece[256];
    for (llama_token tok : generated) {
        if (llama_vocab_is_control(eng->vocab, tok)) continue;
        int32_t n = llama_token_to_piece(eng->vocab, tok, piece, (int32_t)sizeof(piece), 0, false);
        if (n > 0) {
            out_text.append(piece, (size_t)n);
        } else if (n < 0) {
            std::vector<char> big((size_t)(-n) + 1);
            int32_t n2 = llama_token_to_piece(eng->vocab, tok, big.data(), (int32_t)big.size(), 0, false);
            if (n2 > 0) out_text.append(big.data(), (size_t)n2);
        }
    }

    /* Strip any stray <think>...</think> wrapper if a model emits one anyway */
    size_t think_end = out_text.find("</think>");
    if (think_end != std::string::npos) {
        out_text = out_text.substr(think_end + 8);
    }

    /* Trim whitespace */
    size_t s = out_text.find_first_not_of(" \t\r\n");
    size_t e = out_text.find_last_not_of(" \t\r\n");
    std::string trimmed = (s == std::string::npos) ? "" : out_text.substr(s, e - s + 1);

    if (use_lcp_prompt_kv) {
        eng->prior_raw_text = cache_key;
        eng->prior_cleaned_text = trimmed;
        eng->prior_cleaned_tokens = generated;
        eng->prior_completed_eog = !was_aborted && completed_real_eog && ((int32_t)generated.size() < limit);
    }

    res.text = strdup(trimmed.c_str());
    res.generated_tokens = (int32_t)generated.size();
    res.total_ms = elapsed_ms(t_total);
    res.ok = 1;
    return res;
}

FFLlmResult ff_llm_transform_selection(FFLlmEngine *eng,
                                       const char *selected_text,
                                       const char *instruction,
                                       int32_t max_tokens) {
    FFLlmResult res;
    memset(&res, 0, sizeof(res));
    if (!eng || !selected_text || !instruction) {
        res.error = strdup("invalid engine or transform input");
        return res;
    }

    auto t_total = std::chrono::steady_clock::now();
    std::string sys =
        "You are a precise text editor. Transform the user's selected text according to their spoken instruction. "
        "Output ONLY the transformed text with no preamble, no quotes, and no explanation. Never use em dashes (—).";
    std::string user = std::string("Instruction: ") + instruction + "\n\nSelected text:\n" + selected_text;

    const char *tmpl = llama_model_chat_template(eng->model, nullptr);
    std::string rendered;
    if (tmpl && tmpl[0]) {
        llama_chat_message msgs[2] = {
            {"system", sys.c_str()},
            {"user", user.c_str()},
        };
        int32_t cap = (int32_t)(sys.size() + user.size()) * 2 + 512;
        std::vector<char> buf(cap);
        int32_t n = llama_chat_apply_template(tmpl, msgs, 2, true, buf.data(), cap);
        if (n > cap) {
            buf.resize(n + 16);
            n = llama_chat_apply_template(tmpl, msgs, 2, true, buf.data(), (int32_t)buf.size());
        }
        if (n > 0) rendered.assign(buf.data(), (size_t)n);
    }
    if (rendered.empty()) {
        rendered = "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n" +
                   user + "<|im_end|>\n<|im_start|>assistant\n";
    }
    if (eng->cached_disable_thinking) {
        bool has_think = (tmpl && strstr(tmpl, "<think>") != nullptr);
        if (has_think && rendered.find("<think>") == std::string::npos) {
            rendered += "<think>\n\n</think>\n\n";
        }
    }

    std::vector<llama_token> prompt = tokenize_str(eng->vocab, rendered, true, true);
    int32_t n_full = (int32_t)prompt.size();
    int32_t limit = max_tokens > 0 ? max_tokens : 384;
    int32_t room = eng->n_ctx - n_full - 32;
    if (room < 1) {
        res.error = strdup("selected text exceeded context window");
        return res;
    }
    if (limit > room) limit = room;

    /* Clear KV cache for this one-off transform; mark prefix_pinned=false so next dictation re-pins cleanly */
    llama_memory_t mem = llama_get_memory(eng->ctx);
    llama_memory_clear(mem, true);
    eng->prefix_pinned = false;
    eng->kv_prompt_tokens.clear();
    ff_llm_reset_prior(eng);

    auto t_pre = std::chrono::steady_clock::now();
    int32_t rc = decode_chunk(eng, prompt.data(), n_full, 0, true, &res.forward_passes);
    if (rc != 0) {
        res.error = strdup("transform prefill failed");
        return res;
    }
    llama_synchronize(eng->ctx);
    res.prefill_ms = elapsed_ms(t_pre);
    res.prompt_tokens = n_full;

    /* Prepare source tokens for prompt-lookup speculation (many edits copy >60% of selected_text!) */
    std::vector<llama_token> src_tokens = tokenize_str(eng->vocab, std::string(selected_text), false, false);
    std::vector<std::string> src_norm;
    src_norm.reserve(src_tokens.size());
    for (llama_token tok : src_tokens) src_norm.push_back(token_norm_piece(eng->vocab, tok));

    auto t_dec = std::chrono::steady_clock::now();
    std::vector<llama_token> generated;
    generated.reserve((size_t)limit);
    llama_token cur = sample_greedy_ith(eng, -1);
    int32_t pos = n_full;
    int32_t raw_cursor = 0;

    if (cur != LLAMA_TOKEN_NULL && !llama_vocab_is_eog(eng->vocab, cur)) {
        generated.push_back(cur);
        llama_token draft[16];
        while ((int32_t)generated.size() < limit) {
            int32_t d = 0;
            if (!eng->recurrent_or_hybrid) {
                int32_t rem = limit - (int32_t)generated.size();
                d = propose_draft_from_raw(eng->vocab, src_tokens, src_norm, generated,
                                           raw_cursor, std::min(7, rem), draft, nullptr);
                res.draft_proposed += d;
            }
            llama_batch_ext_clear(eng->batch);
            for (int32_t k = 0; k <= d; k++) {
                llama_token tok = (k == 0) ? cur : draft[k - 1];
                int32_t idx = llama_batch_ext_add_token(eng->batch, 0, tok);
                if (idx < 0) break;
                llama_pos p = pos + k;
                llama_batch_ext_set_pos(eng->batch, idx, &p);
                llama_batch_ext_set_output_logits(eng->batch, idx, true);
            }
            if (llama_process(eng->ctx, LLAMA_PROCESS_TYPE_DECODE, eng->batch) != 0) break;
            llama_synchronize(eng->ctx);
            res.forward_passes += 1;

            int32_t n_acc = 0;
            llama_token nxt = LLAMA_TOKEN_NULL;
            bool hit_eog = false;
            for (int32_t k = 0; k <= d; k++) {
                llama_token pred = sample_greedy_ith(eng, k);
                if (k < d && pred == draft[k]) {
                    if (llama_vocab_is_eog(eng->vocab, pred)) { hit_eog = true; break; }
                    generated.push_back(pred);
                    n_acc++;
                    raw_cursor++;
                    if ((int32_t)generated.size() >= limit) { hit_eog = true; break; }
                } else {
                    nxt = pred;
                    break;
                }
            }
            res.draft_accepted += n_acc;
            if (n_acc < d) llama_memory_seq_rm(mem, 0, pos + 1 + n_acc, -1);
            pos += 1 + n_acc;
            if (hit_eog || nxt == LLAMA_TOKEN_NULL || llama_vocab_is_eog(eng->vocab, nxt)) break;
            generated.push_back(nxt);
            cur = nxt;
        }
    }
    res.decode_ms = elapsed_ms(t_dec);

    std::string out_text;
    char piece[256];
    for (llama_token tok : generated) {
        if (llama_vocab_is_control(eng->vocab, tok)) continue;
        int32_t n = llama_token_to_piece(eng->vocab, tok, piece, (int32_t)sizeof(piece), 0, false);
        if (n > 0) out_text.append(piece, (size_t)n);
    }
    size_t te = out_text.find("</think>");
    if (te != std::string::npos) out_text = out_text.substr(te + 8);
    size_t s = out_text.find_first_not_of(" \t\r\n");
    size_t e = out_text.find_last_not_of(" \t\r\n");
    std::string trimmed = (s == std::string::npos) ? "" : out_text.substr(s, e - s + 1);

    res.text = strdup(trimmed.c_str());
    res.generated_tokens = (int32_t)generated.size();
    res.total_ms = elapsed_ms(t_total);
    res.ok = 1;
    return res;
}

void ff_llm_result_free(FFLlmResult *res) {
    if (!res) return;
    free(res->text);
    free(res->error);
    res->text = nullptr;
    res->error = nullptr;
}
