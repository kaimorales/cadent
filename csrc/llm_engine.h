#ifndef CADENT_LLM_ENGINE_H
#define CADENT_LLM_ENGINE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FFLlmEngine FFLlmEngine;

typedef struct {
    char *text;
    double prefill_ms;
    double decode_ms;
    double total_ms;
    int32_t prompt_tokens;
    int32_t cached_prefix_tokens;
    int32_t generated_tokens;
    int32_t draft_proposed;
    int32_t draft_accepted;
    int32_t forward_passes;
    int32_t ok;
    char *error;
} FFLlmResult;

/* Initialize llama/ggml backend once per process. */
void ff_llm_global_init(void);

/* Load a GGUF model onto Metal GPU. n_ctx=2048 keeps KV RAM tiny (<32MB). */
FFLlmEngine *ff_llm_create(const char *model_path,
                           int32_t n_ctx,
                           int32_t n_threads,
                           int32_t use_mlock);
void ff_llm_destroy(FFLlmEngine *eng);

/* Model metadata for reporting & RAM awareness */
uint64_t ff_llm_model_size_bytes(FFLlmEngine *eng);
uint64_t ff_llm_model_params(FFLlmEngine *eng);
int32_t ff_llm_is_recurrent_or_hybrid(FFLlmEngine *eng);

/* Pin the static system prompt + chat template prefix in Metal KV cache.
 * Call once at startup or when instructions/style change.
 * disable_thinking=1 appends empty <think></think> block for Qwen3-style models.
 * Returns number of pinned prefix tokens, or <0 on error. */
int32_t ff_llm_pin_system_prompt(FFLlmEngine *eng,
                                 const char *system_prompt,
                                 int32_t disable_thinking);

/* Run one dictation rewrite.
 * - use_kv_cache: 1 = reuse pinned system prompt KV cache, 0 = full fresh prefill (for A/B bench)
 * - spec_draft_max: 0 = plain greedy decode, >0 (e.g. 7) = raw-transcript n-gram speculative decoding
 * - max_tokens: hard generation cap */
FFLlmResult ff_llm_rewrite(FFLlmEngine *eng,
                           const char *raw_text,
                           int32_t max_tokens,
                           int32_t use_kv_cache,
                           int32_t spec_draft_max);

/* Cross-modal co-execution rewrite:
 * - Reuses longest-common-prefix (LCP) KV cache across growing streaming ASR partials
 * - Returns in ~0.01ms (0 forward passes) on exact anticipatory cache hit
 * - Uses Dual-Regime Output-Space Speculative Verification with 100% exact greedy verification.
 * - Optional `abort_flag`: if non-null and *abort_flag != 0 between passes (pregen preemption),
 *   exits immediately while saving partial LCP KV & generated prefix for the incoming key-up pass! */
FFLlmResult ff_llm_rewrite_coexec(FFLlmEngine *eng,
                                  const char *raw_text,
                                  int32_t max_tokens,
                                  int32_t use_kv_cache,
                                  int32_t spec_draft_max,
                                  int32_t use_prior_coexec);

FFLlmResult ff_llm_rewrite_coexec_ex(FFLlmEngine *eng,
                                     const char *raw_text,
                                     const char *context_prefix,
                                     int32_t max_tokens,
                                     int32_t use_kv_cache,
                                     int32_t spec_draft_max,
                                     int32_t use_prior_coexec,
                                     const volatile int32_t *abort_flag);

/* Voice Transform ("Edit by Voice"): transform `selected_text` according to `instruction`
 * using the already-loaded Metal LLM (zero extra model RAM). */
FFLlmResult ff_llm_transform_selection(FFLlmEngine *eng,
                                       const char *selected_text,
                                       const char *instruction,
                                       int32_t max_tokens);

/* Controlled 3x2 factorial ablation rewrite holding prompt, LCP KV cache, model,
 * and verification scheduler fixed:
 * - use_lcp_prompt_kv: 1 = reuse LCP of cached prompt tokens (capped to L-1), 0 = pinned prefix only
 * - draft_mode: 0 = raw transcript tokens only (Prompt Lookup),
 *               1 = prior cleaned output verbatim (PredGen-style, no trim/stitch),
 *               2 = trimmed prior cleaned output + stitched raw tail + predicted punct (Cadent)
 * - fuse_prefill: 0 = separate delta prefill then verify, 1 = fused [delta_P, draft] pass
 * - allow_exact_hit: 1 = return cached prior output on exact transcript match, 0 = force verification */
FFLlmResult ff_llm_rewrite_ablation(FFLlmEngine *eng,
                                    const char *raw_text,
                                    int32_t max_tokens,
                                    int32_t use_kv_cache,
                                    int32_t spec_draft_max,
                                    int32_t use_lcp_prompt_kv,
                                    int32_t draft_mode,
                                    int32_t fuse_prefill,
                                    int32_t allow_exact_hit);

/* Clear prior streaming utterance draft/KV tracking (keeps pinned system prompt intact). */
void ff_llm_reset_prior(FFLlmEngine *eng);

/* True macOS physical memory footprint (task_vm_info.phys_footprint, includes Metal/ANE). */
uint64_t ff_process_phys_footprint_bytes(void);

void ff_llm_result_free(FFLlmResult *res);

#ifdef __cplusplus
}
#endif

#endif /* CADENT_LLM_ENGINE_H */
