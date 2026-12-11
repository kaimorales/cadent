#ifndef CADENT_MACOS_BRIDGE_H
#define CADENT_MACOS_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- General / AppKit RunLoop ---- */
void ff_app_init(void);
void ff_app_run(void);
void ff_app_stop(void);
void ff_theme_set(int32_t theme_code); /* 0=system, 1=light, 2=dark */
int32_t ff_theme_is_dark(void);
void ff_dispatch_main(void (*fn)(void *), void *ctx);
void ff_free_str(char *s);
int32_t ff_accessibility_trusted(int32_t prompt);
void ff_open_accessibility_settings(void);

/* ---- Native Zero-Permission Global Hotkeys (Carbon RegisterEventHotKey + NSEvent FlagsChanged) ---- */
void ff_hotkeys_init(void (*on_carbon_hk)(int32_t pressed, int32_t keycode, uint64_t cg_flags),
                     void (*on_flags_changed)(int32_t keycode, uint64_t cg_flags));
void ff_hotkeys_set_flags_monitor_enabled(int32_t enabled);
void ff_hotkeys_clear_carbon(void);
void ff_hotkeys_register_carbon(int32_t keycode, uint64_t cg_flags);

/* ---- Frontmost App & Full Multi-Type Clipboard ---- */
char *ff_frontmost_app_name(void);
int32_t ff_frontmost_app_pid(void);

typedef struct FFClipboardSnapshot FFClipboardSnapshot;
FFClipboardSnapshot *ff_clipboard_snapshot(void);
int64_t ff_clipboard_write_text(const char *utf8);
int64_t ff_clipboard_change_count(void);
char *ff_clipboard_read_text(void);
void ff_clipboard_restore(FFClipboardSnapshot *snap, int64_t expected_change_count);
void ff_clipboard_free(FFClipboardSnapshot *snap);

/* ---- Menu Bar ---- */
typedef struct {
    void (*on_open_dashboard)(int32_t tab); /* 0=overview, 1=history, 2=dictionary, 3=settings */
    void (*on_toggle_listening)(void);
    void (*on_toggle_llm)(void);
    void (*on_open_accessibility)(void);
    void (*on_pick_hotkey_mode)(int32_t mode); /* 0=push_to_talk, 1=toggle */
    void (*on_pick_trigger)(const char *spec);
    void (*on_record_trigger)(void);
    void (*on_pick_asr)(const char *name);
    void (*on_pick_llm_model)(const char *filename);
    void (*on_download_preset)(const char *preset_id);
    void (*on_open_models_dir)(void);
    void (*on_pick_position)(int32_t pos);
    void (*on_copy_last)(void);
    void (*on_edit_config)(void);
    void (*on_reload_config)(void);
    void (*on_quit)(void);
} FFMenuCallbacks;

/* state: 0=idle, 1=recording, 2=latched, 3=working, 4=paused, 5=error */
void ff_menubar_init(const FFMenuCallbacks *cbs);
void ff_menubar_update(int32_t state,
                       const char *status_text,
                       int32_t listening,
                       int32_t llm_enabled,
                       int32_t needs_accessibility,
                       int32_t hotkey_mode,
                       const char *trigger_spec,
                       const char *trigger_label,
                       const char *asr_name,
                       int32_t position,
                       const char *stats_line);
void ff_menubar_set_models(const char *const *gguf_names,
                           int32_t gguf_count,
                           const char *active_llm,
                           int32_t installed_mask,
                           const char *downloading_text);

/* ---- Floating Pill Overlay ---- */
/* pos: 0=bottom, 1=left, 2=right */
void ff_overlay_init(void (*on_stop)(void),
                     void (*on_cancel)(void),
                     void (*on_copy)(const char *text));
void ff_overlay_set_position(int32_t pos);
void ff_overlay_push_level(float rms);
void ff_overlay_set_partial(const char *utf8_or_null);
void ff_overlay_show_recording(void);
void ff_overlay_show_latched(void);
void ff_overlay_show_working(void);
void ff_overlay_show_toast(const char *title, const char *subtitle, double seconds);
void ff_overlay_show_card(const char *text);
void ff_overlay_hide(void);

/* ---- Native Workbench Desktop App Window (Stats, History, Dictionary, Engine) ---- */
typedef struct {
    void (*on_refresh)(const char *search_query, const char *app_filter);
    void (*on_copy_text)(const char *text);
    void (*on_delete_entry)(int64_t id);
    void (*on_clear_history)(void);
    void (*on_export_history)(void);
    void (*on_add_dict)(const char *from_str, const char *to_str);
    void (*on_remove_dict)(const char *from_str);
    void (*on_add_snippet)(const char *trigger, const char *expansion);
    void (*on_remove_snippet)(const char *trigger);
    void (*on_set_bool)(const char *key, int32_t value);
    void (*on_set_string)(const char *key, const char *value);
    void (*on_record_trigger)(void);
    void (*on_download_preset)(const char *preset_id);
    void (*on_open_models_dir)(void);
    void (*on_open_accessibility)(void);
} FFDashboardCallbacks;

void ff_dashboard_init(const FFDashboardCallbacks *cbs);
void ff_dashboard_show(int32_t tab);
void ff_dashboard_update_json(const char *state_json);
void ff_dashboard_theme_changed(void);

/* ---- In-Process Apple On-Device Speech (SFSpeechRecognizer) ---- */
typedef struct FFSpeechEngine FFSpeechEngine;

/* status: 0=ok, 1=silent, 2=failed */
typedef struct {
    char *text;
    double finalize_ms;
    int32_t status;
    int32_t resets;
    char *error;
} FFSpeechResult;

FFSpeechEngine *ff_speech_create(const char *locale);
void ff_speech_destroy(FFSpeechEngine *eng);
/* returns: 1=authorized+onDevice, 0=notDetermined, -1=denied/restricted, -2=unsupported */
int32_t ff_speech_auth_status(FFSpeechEngine *eng);
int32_t ff_speech_request_auth(void);
double ff_speech_warmup(FFSpeechEngine *eng);

/* Streaming session: await_context=1 queues audio briefly until ff_speech_apply_context or 80ms */
int32_t ff_speech_start_session(FFSpeechEngine *eng,
                                int32_t sample_rate,
                                const char *const *context_strings,
                                int32_t context_count,
                                int32_t await_context);
void ff_speech_apply_context(FFSpeechEngine *eng,
                             const char *const *context_strings,
                             int32_t context_count);
void ff_speech_push_pcm_f32(FFSpeechEngine *eng, const float *samples, int32_t count);
char *ff_speech_get_partial(FFSpeechEngine *eng);
FFSpeechResult ff_speech_stop_session(FFSpeechEngine *eng, double timeout_s);
void ff_speech_cancel_session(FFSpeechEngine *eng);

/* Batch transcription of in-memory 16kHz/N-Hz float32 PCM (for benchmarks & fallback) */
FFSpeechResult ff_speech_transcribe_pcm_f32(FFSpeechEngine *eng,
                                            const float *samples,
                                            int32_t count,
                                            int32_t sample_rate,
                                            const char *const *context_strings,
                                            int32_t context_count,
                                            double timeout_s);
void ff_speech_result_free(FFSpeechResult *res);

/* ---- Native CoreML / Apple Neural Engine Nemotron 0.6B INT8 Streaming ASR ---- */
typedef struct FFCoreMLNemotron FFCoreMLNemotron;
FFCoreMLNemotron *ff_coreml_nemotron_create(const char *model_dir);
void ff_coreml_nemotron_destroy(FFCoreMLNemotron *eng);
void ff_coreml_nemotron_reset(FFCoreMLNemotron *eng);
void ff_coreml_nemotron_set_context(FFCoreMLNemotron *eng,
                                    const char *const *hints,
                                    int32_t hint_count);
void ff_coreml_nemotron_push_pcm(FFCoreMLNemotron *eng, const float *samples, int32_t count);
char *ff_coreml_nemotron_get_partial(FFCoreMLNemotron *eng);
char *ff_coreml_nemotron_finish(FFCoreMLNemotron *eng, double *finalize_ms_out);

#ifdef __cplusplus
}
#endif

#endif /* CADENT_MACOS_BRIDGE_H */
