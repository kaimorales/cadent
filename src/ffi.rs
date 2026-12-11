#![allow(dead_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_float, c_int, c_void};

#[repr(C)]
pub struct FFClipboardSnapshot {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FFSpeechEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FFLlmEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FFCoreMLNemotron {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FFMenuCallbacks {
    pub on_open_dashboard: Option<extern "C" fn(i32)>,
    pub on_toggle_listening: Option<extern "C" fn()>,
    pub on_toggle_llm: Option<extern "C" fn()>,
    pub on_open_accessibility: Option<extern "C" fn()>,
    pub on_pick_hotkey_mode: Option<extern "C" fn(i32)>,
    pub on_pick_trigger: Option<extern "C" fn(*const c_char)>,
    pub on_record_trigger: Option<extern "C" fn()>,
    pub on_pick_asr: Option<extern "C" fn(*const c_char)>,
    pub on_pick_llm_model: Option<extern "C" fn(*const c_char)>,
    pub on_download_preset: Option<extern "C" fn(*const c_char)>,
    pub on_open_models_dir: Option<extern "C" fn()>,
    pub on_pick_position: Option<extern "C" fn(i32)>,
    pub on_copy_last: Option<extern "C" fn()>,
    pub on_edit_config: Option<extern "C" fn()>,
    pub on_reload_config: Option<extern "C" fn()>,
    pub on_quit: Option<extern "C" fn()>,
}

#[repr(C)]
pub struct FFDashboardCallbacks {
    pub on_refresh: Option<extern "C" fn(*const c_char, *const c_char)>,
    pub on_copy_text: Option<extern "C" fn(*const c_char)>,
    pub on_delete_entry: Option<extern "C" fn(i64)>,
    pub on_clear_history: Option<extern "C" fn()>,
    pub on_export_history: Option<extern "C" fn()>,
    pub on_add_dict: Option<extern "C" fn(*const c_char, *const c_char)>,
    pub on_remove_dict: Option<extern "C" fn(*const c_char)>,
    pub on_add_snippet: Option<extern "C" fn(*const c_char, *const c_char)>,
    pub on_remove_snippet: Option<extern "C" fn(*const c_char)>,
    pub on_set_bool: Option<extern "C" fn(*const c_char, i32)>,
    pub on_set_string: Option<extern "C" fn(*const c_char, *const c_char)>,
    pub on_record_trigger: Option<extern "C" fn()>,
    pub on_download_preset: Option<extern "C" fn(*const c_char)>,
    pub on_open_models_dir: Option<extern "C" fn()>,
    pub on_open_accessibility: Option<extern "C" fn()>,
}

#[repr(C)]
pub struct FFSpeechResult {
    pub text: *mut c_char,
    pub finalize_ms: c_double,
    pub status: i32,
    pub resets: i32,
    pub error: *mut c_char,
}

#[repr(C)]
pub struct FFLlmResult {
    pub text: *mut c_char,
    pub prefill_ms: c_double,
    pub decode_ms: c_double,
    pub total_ms: c_double,
    pub prompt_tokens: i32,
    pub cached_prefix_tokens: i32,
    pub generated_tokens: i32,
    pub draft_proposed: i32,
    pub draft_accepted: i32,
    pub forward_passes: i32,
    pub ok: i32,
    pub error: *mut c_char,
}

unsafe extern "C" {
    // Lifecycle & AppKit
    pub fn ff_app_init();
    pub fn ff_app_run();
    pub fn ff_app_stop();
    pub fn ff_theme_set(theme_code: i32);
    pub fn ff_dispatch_main(func: extern "C" fn(*mut c_void), ctx: *mut c_void);
    pub fn ff_free_str(s: *mut c_char);
    pub fn ff_accessibility_trusted(prompt: i32) -> i32;
    pub fn ff_open_accessibility_settings();

    // Native Carbon + NSEvent zero-permission hotkey layer
    pub fn ff_hotkeys_init(
        on_carbon_hk: Option<extern "C" fn(i32, i32, u64)>,
        on_flags_changed: Option<extern "C" fn(i32, u64)>,
    );
    pub fn ff_hotkeys_set_flags_monitor_enabled(enabled: i32);
    pub fn ff_hotkeys_clear_carbon();
    pub fn ff_hotkeys_register_carbon(keycode: i32, cg_flags: u64);

    // Frontmost app & full multi-type clipboard
    pub fn ff_frontmost_app_name() -> *mut c_char;
    pub fn ff_frontmost_app_pid() -> i32;
    pub fn ff_clipboard_snapshot() -> *mut FFClipboardSnapshot;
    pub fn ff_clipboard_write_text(utf8: *const c_char) -> i64;
    pub fn ff_clipboard_change_count() -> i64;
    pub fn ff_clipboard_read_text() -> *mut c_char;
    pub fn ff_clipboard_restore(snap: *mut FFClipboardSnapshot, expected_change_count: i64);
    pub fn ff_clipboard_free(snap: *mut FFClipboardSnapshot);

    // Menu bar
    pub fn ff_menubar_init(cbs: *const FFMenuCallbacks);
    pub fn ff_menubar_update(
        state: i32,
        status_text: *const c_char,
        listening: i32,
        llm_enabled: i32,
        needs_accessibility: i32,
        hotkey_mode: i32,
        trigger_spec: *const c_char,
        trigger_label: *const c_char,
        asr_name: *const c_char,
        position: i32,
        stats_line: *const c_char,
    );
    pub fn ff_menubar_set_models(
        gguf_names: *const *const c_char,
        gguf_count: i32,
        active_llm: *const c_char,
        installed_mask: i32,
        downloading_text: *const c_char,
    );

    // Floating pill overlay
    pub fn ff_overlay_init(
        on_stop: Option<extern "C" fn()>,
        on_cancel: Option<extern "C" fn()>,
        on_copy: Option<extern "C" fn(*const c_char)>,
    );
    pub fn ff_overlay_set_position(pos: i32);
    pub fn ff_overlay_push_level(rms: c_float);
    pub fn ff_overlay_set_partial(utf8_or_null: *const c_char);
    pub fn ff_overlay_show_recording();
    pub fn ff_overlay_show_latched();
    pub fn ff_overlay_show_working();
    pub fn ff_overlay_show_toast(title: *const c_char, subtitle: *const c_char, seconds: c_double);
    pub fn ff_overlay_show_card(text: *const c_char);
    pub fn ff_overlay_hide();

    // Native Workbench desktop app window
    pub fn ff_dashboard_init(cbs: *const FFDashboardCallbacks);
    pub fn ff_dashboard_show(tab: i32);
    pub fn ff_dashboard_update_json(state_json: *const c_char);

    // In-process Apple Speech
    pub fn ff_speech_create(locale: *const c_char) -> *mut FFSpeechEngine;
    pub fn ff_speech_destroy(eng: *mut FFSpeechEngine);
    pub fn ff_speech_auth_status(eng: *mut FFSpeechEngine) -> i32;
    pub fn ff_speech_request_auth() -> i32;
    pub fn ff_speech_warmup(eng: *mut FFSpeechEngine) -> c_double;
    pub fn ff_speech_start_session(
        eng: *mut FFSpeechEngine,
        sample_rate: i32,
        context_strings: *const *const c_char,
        context_count: i32,
        await_context: i32,
    ) -> i32;
    pub fn ff_speech_apply_context(
        eng: *mut FFSpeechEngine,
        context_strings: *const *const c_char,
        context_count: i32,
    );
    pub fn ff_speech_push_pcm_f32(eng: *mut FFSpeechEngine, samples: *const c_float, count: i32);
    pub fn ff_speech_get_partial(eng: *mut FFSpeechEngine) -> *mut c_char;
    pub fn ff_speech_stop_session(eng: *mut FFSpeechEngine, timeout_s: c_double) -> FFSpeechResult;
    pub fn ff_speech_cancel_session(eng: *mut FFSpeechEngine);
    pub fn ff_speech_transcribe_pcm_f32(
        eng: *mut FFSpeechEngine,
        samples: *const c_float,
        count: i32,
        sample_rate: i32,
        context_strings: *const *const c_char,
        context_count: i32,
        timeout_s: c_double,
    ) -> FFSpeechResult;
    pub fn ff_speech_result_free(res: *mut FFSpeechResult);

    // In-process llama.cpp Metal engine
    pub fn ff_llm_global_init();
    pub fn ff_llm_create(
        model_path: *const c_char,
        n_ctx: i32,
        n_threads: i32,
        use_mlock: i32,
    ) -> *mut FFLlmEngine;
    pub fn ff_llm_destroy(eng: *mut FFLlmEngine);
    pub fn ff_llm_model_size_bytes(eng: *mut FFLlmEngine) -> u64;
    pub fn ff_llm_model_params(eng: *mut FFLlmEngine) -> u64;
    pub fn ff_llm_is_recurrent_or_hybrid(eng: *mut FFLlmEngine) -> c_int;
    pub fn ff_llm_pin_system_prompt(
        eng: *mut FFLlmEngine,
        system_prompt: *const c_char,
        disable_thinking: i32,
    ) -> i32;
    pub fn ff_llm_rewrite(
        eng: *mut FFLlmEngine,
        raw_text: *const c_char,
        max_tokens: i32,
        use_kv_cache: i32,
        spec_draft_max: i32,
    ) -> FFLlmResult;
    pub fn ff_llm_rewrite_coexec(
        eng: *mut FFLlmEngine,
        raw_text: *const c_char,
        max_tokens: i32,
        use_kv_cache: i32,
        spec_draft_max: i32,
        use_prior_coexec: i32,
    ) -> FFLlmResult;
    pub fn ff_llm_rewrite_coexec_ex(
        eng: *mut FFLlmEngine,
        raw_text: *const c_char,
        context_prefix: *const c_char,
        max_tokens: i32,
        use_kv_cache: i32,
        spec_draft_max: i32,
        use_prior_coexec: i32,
        abort_flag: *const i32,
    ) -> FFLlmResult;
    pub fn ff_llm_transform_selection(
        eng: *mut FFLlmEngine,
        selected_text: *const c_char,
        instruction: *const c_char,
        max_tokens: i32,
    ) -> FFLlmResult;
    pub fn ff_llm_rewrite_ablation(
        eng: *mut FFLlmEngine,
        raw_text: *const c_char,
        max_tokens: i32,
        use_kv_cache: i32,
        spec_draft_max: i32,
        use_lcp_prompt_kv: i32,
        draft_mode: i32,
        fuse_prefill: i32,
        allow_exact_hit: i32,
    ) -> FFLlmResult;
    pub fn ff_llm_reset_prior(eng: *mut FFLlmEngine);
    pub fn ff_process_phys_footprint_bytes() -> u64;
    pub fn ff_llm_result_free(res: *mut FFLlmResult);

    // Native CoreML / Apple Neural Engine Nemotron 0.6B INT8 streaming ASR
    pub fn ff_coreml_nemotron_create(model_dir: *const c_char) -> *mut FFCoreMLNemotron;
    pub fn ff_coreml_nemotron_destroy(eng: *mut FFCoreMLNemotron);
    pub fn ff_coreml_nemotron_reset(eng: *mut FFCoreMLNemotron);
    pub fn ff_coreml_nemotron_set_context(
        eng: *mut FFCoreMLNemotron,
        hints: *const *const c_char,
        hint_count: i32,
    );
    pub fn ff_coreml_nemotron_push_pcm(
        eng: *mut FFCoreMLNemotron,
        samples: *const c_float,
        count: i32,
    );
    pub fn ff_coreml_nemotron_get_partial(eng: *mut FFCoreMLNemotron) -> *mut c_char;
    pub fn ff_coreml_nemotron_finish(
        eng: *mut FFCoreMLNemotron,
        finalize_ms_out: *mut c_double,
    ) -> *mut c_char;
}

pub fn to_cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_else(|_| CString::new("").unwrap())
}

pub unsafe fn take_c_string(ptr: *mut c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
    unsafe { ff_free_str(ptr) };
    Some(s)
}

pub fn frontmost_app_name() -> String {
    unsafe { take_c_string(ff_frontmost_app_name()) }.unwrap_or_default()
}

pub fn frontmost_app_pid() -> i32 {
    unsafe { ff_frontmost_app_pid() }
}

pub fn show_toast(title: &str, subtitle: &str, seconds: f64) {
    let t = to_cstring(title);
    let s = to_cstring(subtitle);
    unsafe { ff_overlay_show_toast(t.as_ptr(), s.as_ptr(), seconds) };
}

pub fn show_card(text: &str) {
    let t = to_cstring(text);
    unsafe { ff_overlay_show_card(t.as_ptr()) };
}
