//! Single-owner Engine actor.
//!
//! ONE thread owns all mutable dictation state (Idle / Recording / Latched / Processing),
//! audio capture, ASR session, LLM manager, and history DB. Hotkeys, menu bar clicks, and
//! overlay buttons ONLY send lightweight `EngineCmd` messages over a lock-free channel.
//! Result: zero race conditions, zero stale-worker overwrites, live config & hotkey reloads.

use crate::asr::{AsrBackend, build_asr_backend};
use crate::audio::{AudioCapture, TARGET_SAMPLE_RATE};
use crate::config::{Config, DictEntry, data_dir, discover_gguf_paths, models_dir};
use crate::context::{self, ScreenContext};
use crate::ffi::{
    FFDashboardCallbacks, FFMenuCallbacks, ff_accessibility_trusted, ff_app_stop,
    ff_dashboard_init, ff_dashboard_show, ff_dashboard_update_json, ff_dispatch_main,
    ff_menubar_init, ff_menubar_set_models, ff_menubar_update, ff_open_accessibility_settings,
    ff_overlay_hide, ff_overlay_init, ff_overlay_set_partial, ff_overlay_set_position,
    ff_overlay_show_latched, ff_overlay_show_recording, ff_overlay_show_working, ff_theme_set,
    show_toast, to_cstring,
};
use crate::history::History;
use crate::hotkey::{HotkeyEvent, HotkeyHandle, format_trigger_label};
use crate::inject::{self, DeliveryMethod};
use crate::llm::StreamingLlmPipeline;
use crate::models::{self, DownloadOutcome};
use crate::pipeline::{AppProfile, FastPipeline, classify_app, is_transform_instruction};
use crossbeam_channel::{Receiver, Sender, select, tick, unbounded};
use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

pub enum EngineCmd {
    Hotkey(HotkeyEvent),
    HotkeyReady,
    OpenDashboard(i32),
    DashRefresh { query: String, app_filter: String },
    DashCopyText(String),
    DashDeleteEntry(i64),
    DashClearHistory,
    DashExportHistory,
    DashAddDict { from: String, to: String },
    DashRemoveDict(String),
    DashAddSnippet { trigger: String, expansion: String },
    DashRemoveSnippet(String),
    DashSetBool { key: String, value: bool },
    DashSetString { key: String, value: String },
    ToggleListening,
    ToggleLlm,
    OpenAccessibility,
    PickHotkeyMode(i32),
    PickTrigger(String),
    RecordTrigger,
    PickAsr(String),
    PickLlmModel(String),
    DownloadPreset(String),
    DownloadProgress(String),
    DownloadFinished(Result<DownloadOutcome, String>),
    OpenModelsDir,
    PickPosition(i32),
    CopyLast,
    EditConfig,
    ReloadConfig,
    OverlayStop,
    OverlayCancel,
    OverlayCopy(String),
    Quit,
}

static CMD_TX: OnceLock<Sender<EngineCmd>> = OnceLock::new();

fn send_cmd(cmd: EngineCmd) {
    if let Some(tx) = CMD_TX.get() {
        let _ = tx.try_send(cmd);
    }
}

fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

extern "C" fn cb_open_dashboard(tab: i32) { send_cmd(EngineCmd::OpenDashboard(tab)); }
extern "C" fn cb_dash_refresh(q: *const c_char, app: *const c_char) {
    send_cmd(EngineCmd::DashRefresh {
        query: cstr_to_string(q),
        app_filter: cstr_to_string(app),
    });
}
extern "C" fn cb_dash_copy(text: *const c_char) { send_cmd(EngineCmd::DashCopyText(cstr_to_string(text))); }
extern "C" fn cb_dash_delete(id: i64) { send_cmd(EngineCmd::DashDeleteEntry(id)); }
extern "C" fn cb_dash_clear() { send_cmd(EngineCmd::DashClearHistory); }
extern "C" fn cb_dash_export() { send_cmd(EngineCmd::DashExportHistory); }
extern "C" fn cb_dash_add_dict(from: *const c_char, to: *const c_char) {
    send_cmd(EngineCmd::DashAddDict { from: cstr_to_string(from), to: cstr_to_string(to) });
}
extern "C" fn cb_dash_remove_dict(from: *const c_char) {
    send_cmd(EngineCmd::DashRemoveDict(cstr_to_string(from)));
}
extern "C" fn cb_dash_add_snippet(trigger: *const c_char, expansion: *const c_char) {
    send_cmd(EngineCmd::DashAddSnippet {
        trigger: cstr_to_string(trigger),
        expansion: cstr_to_string(expansion),
    });
}
extern "C" fn cb_dash_remove_snippet(trigger: *const c_char) {
    send_cmd(EngineCmd::DashRemoveSnippet(cstr_to_string(trigger)));
}
extern "C" fn cb_dash_set_bool(key: *const c_char, value: i32) {
    send_cmd(EngineCmd::DashSetBool { key: cstr_to_string(key), value: value != 0 });
}
extern "C" fn cb_dash_set_string(key: *const c_char, value: *const c_char) {
    send_cmd(EngineCmd::DashSetString { key: cstr_to_string(key), value: cstr_to_string(value) });
}

extern "C" fn cb_toggle_listening() { send_cmd(EngineCmd::ToggleListening); }
extern "C" fn cb_toggle_llm() { send_cmd(EngineCmd::ToggleLlm); }
extern "C" fn cb_open_accessibility() { send_cmd(EngineCmd::OpenAccessibility); }
extern "C" fn cb_pick_hotkey_mode(mode: i32) { send_cmd(EngineCmd::PickHotkeyMode(mode)); }
extern "C" fn cb_pick_trigger(spec: *const c_char) {
    if !spec.is_null() {
        let s = unsafe { CStr::from_ptr(spec) }.to_string_lossy().into_owned();
        send_cmd(EngineCmd::PickTrigger(s));
    }
}
extern "C" fn cb_record_trigger() { send_cmd(EngineCmd::RecordTrigger); }
extern "C" fn cb_pick_asr(name: *const c_char) {
    if !name.is_null() {
        let s = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
        send_cmd(EngineCmd::PickAsr(s));
    }
}
extern "C" fn cb_pick_llm_model(name: *const c_char) {
    if !name.is_null() {
        let s = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
        send_cmd(EngineCmd::PickLlmModel(s));
    }
}
extern "C" fn cb_download_preset(id: *const c_char) {
    if !id.is_null() {
        let s = unsafe { CStr::from_ptr(id) }.to_string_lossy().into_owned();
        send_cmd(EngineCmd::DownloadPreset(s));
    }
}
extern "C" fn cb_open_models_dir() { send_cmd(EngineCmd::OpenModelsDir); }
extern "C" fn cb_pick_pos(pos: i32) { send_cmd(EngineCmd::PickPosition(pos)); }
extern "C" fn cb_copy_last() { send_cmd(EngineCmd::CopyLast); }
extern "C" fn cb_edit_config() { send_cmd(EngineCmd::EditConfig); }
extern "C" fn cb_reload_config() { send_cmd(EngineCmd::ReloadConfig); }
extern "C" fn cb_quit() { send_cmd(EngineCmd::Quit); }
extern "C" fn cb_overlay_stop() { send_cmd(EngineCmd::OverlayStop); }
extern "C" fn cb_overlay_cancel() { send_cmd(EngineCmd::OverlayCancel); }
extern "C" fn cb_overlay_copy(text: *const c_char) {
    if !text.is_null() {
        let s = unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned();
        send_cmd(EngineCmd::OverlayCopy(s));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunState {
    Idle,
    Recording,
    Latched,
    Working,
}

pub fn run_app(cfg: Config, cfg_path: PathBuf, open_window: bool) -> anyhow::Result<()> {
    unsafe { crate::ffi::ff_app_init() };

    let (cmd_tx, cmd_rx) = unbounded::<EngineCmd>();
    let _ = CMD_TX.set(cmd_tx.clone());

    // Install menu bar, Workbench dashboard window, and floating pill on main thread
    let cbs = FFMenuCallbacks {
        on_open_dashboard: Some(cb_open_dashboard),
        on_toggle_listening: Some(cb_toggle_listening),
        on_toggle_llm: Some(cb_toggle_llm),
        on_open_accessibility: Some(cb_open_accessibility),
        on_pick_hotkey_mode: Some(cb_pick_hotkey_mode),
        on_pick_trigger: Some(cb_pick_trigger),
        on_record_trigger: Some(cb_record_trigger),
        on_pick_asr: Some(cb_pick_asr),
        on_pick_llm_model: Some(cb_pick_llm_model),
        on_download_preset: Some(cb_download_preset),
        on_open_models_dir: Some(cb_open_models_dir),
        on_pick_position: Some(cb_pick_pos),
        on_copy_last: Some(cb_copy_last),
        on_edit_config: Some(cb_edit_config),
        on_reload_config: Some(cb_reload_config),
        on_quit: Some(cb_quit),
    };
    let dash_cbs = FFDashboardCallbacks {
        on_refresh: Some(cb_dash_refresh),
        on_copy_text: Some(cb_dash_copy),
        on_delete_entry: Some(cb_dash_delete),
        on_clear_history: Some(cb_dash_clear),
        on_export_history: Some(cb_dash_export),
        on_add_dict: Some(cb_dash_add_dict),
        on_remove_dict: Some(cb_dash_remove_dict),
        on_add_snippet: Some(cb_dash_add_snippet),
        on_remove_snippet: Some(cb_dash_remove_snippet),
        on_set_bool: Some(cb_dash_set_bool),
        on_set_string: Some(cb_dash_set_string),
        on_record_trigger: Some(cb_record_trigger),
        on_download_preset: Some(cb_download_preset),
        on_open_models_dir: Some(cb_open_models_dir),
        on_open_accessibility: Some(cb_open_accessibility),
    };
    unsafe {
        ff_theme_set(cfg.overlay.theme_code());
        ff_menubar_init(&cbs);
        ff_dashboard_init(&dash_cbs);
        ff_overlay_init(Some(cb_overlay_stop), Some(cb_overlay_cancel), Some(cb_overlay_copy));
        ff_overlay_set_position(cfg.overlay.position_code());
        if open_window {
            ff_dashboard_show(0);
        }
    }

    // Install zero-permission Carbon + NSEvent hotkeys (plus CGEventTap if Accessibility is granted)
    let (hk_tx, hk_rx) = unbounded::<HotkeyEvent>();
    let hotkey_handle = Arc::new(Mutex::new(HotkeyHandle::install(&cfg.hotkey, hk_tx)));
    if !HotkeyHandle::check_accessibility() {
        warn!("Accessibility not granted — prompting via AXIsProcessTrustedWithOptions");
        unsafe { ff_accessibility_trusted(1) };
        show_toast(
            "Accessibility needed for auto-paste",
            "Enable Cadent in Privacy & Security > Accessibility",
            5.0,
        );
    }

    // Forward hotkey events straight into unified EngineCmd channel
    let fwd_tx = cmd_tx.clone();
    std::thread::Builder::new()
        .name("cadent-hk-fwd".into())
        .spawn(move || {
            while let Ok(ev) = hk_rx.recv() {
                let _ = fwd_tx.send(EngineCmd::Hotkey(ev));
            }
        })?;

    // Spawn the single-owner Engine actor thread
    let hk_arc = Arc::clone(&hotkey_handle);
    let cmd_tx_retry = cmd_tx;
    std::thread::Builder::new()
        .name("cadent-engine".into())
        .spawn(move || {
            let mut actor = EngineActor::new(cfg, cfg_path, hk_arc, cmd_tx_retry);
            actor.run(cmd_rx);
        })?;

    // Main thread owns AppKit NSRunLoop + Carbon/NSEvent/CGEventTap hotkeys
    unsafe { crate::ffi::ff_app_run() };
    Ok(())
}

struct TapAttachCtx {
    hotkey: Arc<Mutex<HotkeyHandle>>,
    cmd_tx: Sender<EngineCmd>,
}

extern "C" fn attach_cg_tap_on_main(raw: *mut std::ffi::c_void) {
    if raw.is_null() {
        return;
    }
    let ctx = unsafe { Box::from_raw(raw as *mut TapAttachCtx) };
    let attached = ctx
        .hotkey
        .lock()
        .map(|mut hk| hk.try_attach_cg_tap())
        .unwrap_or(false);
    if attached {
        let _ = ctx.cmd_tx.try_send(EngineCmd::HotkeyReady);
    }
}

struct EngineActor {
    cfg: Config,
    cfg_path: PathBuf,
    hotkey: Arc<Mutex<HotkeyHandle>>,
    cmd_tx: Sender<EngineCmd>,
    audio: AudioCapture,
    asr: Option<Box<dyn AsrBackend>>,
    llm: StreamingLlmPipeline,
    pipeline: FastPipeline,
    history: Option<History>,
    enabled: bool,
    state: RunState,
    started_at: Option<Instant>,
    audio_samples_this_press: usize,
    last_text: String,
    last_error: Option<String>,
    downloading: Option<String>,
    pending_ctx_rx: Option<crossbeam_channel::Receiver<ScreenContext>>,
    latest_ctx: ScreenContext,
    pending_clip_rx: Option<crossbeam_channel::Receiver<inject::PreSnapshot>>,
    pre_snap: Option<inject::PreSnapshot>,
    audio_poll_buf: Vec<f32>,
    dash_query: String,
    dash_app_filter: String,
    last_overlay_partial: String,
}

impl EngineActor {
    fn new(
        cfg: Config,
        cfg_path: PathBuf,
        hotkey: Arc<Mutex<HotkeyHandle>>,
        cmd_tx: Sender<EngineCmd>,
    ) -> Self {
        let history = History::open(&data_dir().join("cadent.db")).ok();
        let pipeline = FastPipeline::from_config(&cfg);
        let audio = AudioCapture::new(cfg.audio.clone());
        let llm = StreamingLlmPipeline::new(&cfg);

        let mut actor = Self {
            cfg,
            cfg_path,
            hotkey,
            cmd_tx,
            audio,
            asr: None,
            llm,
            pipeline,
            history,
            enabled: true,
            state: RunState::Idle,
            started_at: None,
            audio_samples_this_press: 0,
            last_text: String::new(),
            last_error: None,
            downloading: None,
            pending_ctx_rx: None,
            latest_ctx: ScreenContext::default(),
            pending_clip_rx: None,
            pre_snap: None,
            audio_poll_buf: Vec::with_capacity(4096),
            dash_query: String::new(),
            dash_app_filter: String::new(),
            last_overlay_partial: String::new(),
        };
        inject::warmup_event_source();
        actor.load_asr();
        // Pre-warm LLM in background if configured and file exists
        if actor.cfg.llm.enabled && actor.llm.is_model_available() {
            if let Err(e) = actor.llm.ensure_loaded() {
                warn!("initial LLM load failed: {e}");
            }
        } else if !models::is_preset_installed("recommended") && discover_gguf_paths().is_empty() {
            show_toast(
                "Models not installed",
                "Menu Bar → Models → Recommended stack",
                5.0,
            );
        }
        actor.sync_menu();
        actor.sync_models_menu();
        actor.push_dashboard_state();
        actor
    }

    fn push_dashboard_state(&self) {
        let ax_ok = HotkeyHandle::check_accessibility();
        let has_tap = self.hotkey.lock().map(|hk| hk.has_cg_tap()).unwrap_or(false);
        let needs_ax = !ax_ok || !has_tap;
        let status_text = if let Some(dl) = &self.downloading {
            dl.clone()
        } else if !self.enabled {
            "Paused".into()
        } else {
            match self.state {
                RunState::Idle => "Ready".into(),
                RunState::Recording | RunState::Latched => "Recording".into(),
                RunState::Working => "Transcribing".into(),
            }
        };
        let stats = self
            .history
            .as_ref()
            .map(|h| h.detailed_stats())
            .unwrap_or_default();
        let history_rows = self
            .history
            .as_ref()
            .map(|h| h.list_recent(&self.dash_query, &self.dash_app_filter, 200))
            .unwrap_or_default();
        let gguf_models: Vec<String> = discover_gguf_paths()
            .into_iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect();
        let mut snippets_vec: Vec<serde_json::Value> = self
            .cfg
            .snippets
            .iter()
            .map(|(k, v)| serde_json::json!({ "trigger": k, "expansion": v }))
            .collect();
        snippets_vec.sort_by(|a, b| a["trigger"].as_str().cmp(&b["trigger"].as_str()));

        let payload = serde_json::json!({
            "status_text": status_text,
            "trigger_label": format_trigger_label(&self.cfg.hotkey.primary_trigger()),
            "hotkey_mode": self.cfg.hotkey.mode_code(),
            "asr_engine": self.asr.as_ref().map(|a| a.name()).unwrap_or(self.cfg.asr.engine.as_str()),
            "llm_enabled": self.cfg.llm.enabled,
            "llm_model": self.cfg.llm.model_path,
            "llm_mode": self.cfg.llm.mode,
            "auto_app_profiles": self.cfg.style.auto_app_profiles,
            "voice_transform": self.cfg.output.voice_transform,
            "live_preview": self.cfg.overlay.live_preview,
            "theme": self.cfg.overlay.theme,
            "style_preset": self.cfg.style.preset,
            "needs_accessibility": needs_ax,
            "gguf_models": gguf_models,
            "dictionary": self.cfg.dictionary,
            "snippets": snippets_vec,
            "stats": stats,
            "history": history_rows,
        });
        if let Ok(json_str) = serde_json::to_string(&payload) {
            let c = to_cstring(&json_str);
            unsafe { ff_dashboard_update_json(c.as_ptr()) };
        }
    }

    fn sync_models_menu(&self) {
        let ggufs: Vec<std::ffi::CString> = discover_gguf_paths()
            .into_iter()
            .filter_map(|p| p.file_name().map(|n| to_cstring(&n.to_string_lossy())))
            .collect();
        let ptrs: Vec<*const c_char> = ggufs.iter().map(|c| c.as_ptr()).collect();
        let active = to_cstring(&self.cfg.llm.model_path);
        let mask = models::installed_presets_mask();
        let dl = to_cstring(self.downloading.as_deref().unwrap_or(""));
        unsafe {
            ff_menubar_set_models(
                ptrs.as_ptr(),
                ptrs.len() as i32,
                active.as_ptr(),
                mask,
                dl.as_ptr(),
            );
        }
    }

    fn load_asr(&mut self) {
        self.asr = None;
        match build_asr_backend(&self.cfg.asr, TARGET_SAMPLE_RATE) {
            Ok(b) => {
                self.last_error = None;
                self.asr = Some(b);
            }
            Err(e) => {
                warn!("primary ASR '{}' failed ({e}); trying Apple Speech fallback", self.cfg.asr.engine);
                let mut fallback_cfg = self.cfg.asr.clone();
                fallback_cfg.engine = "apple".into();
                match build_asr_backend(&fallback_cfg, TARGET_SAMPLE_RATE) {
                    Ok(b) => {
                        self.last_error = Some(format!("{} unavailable, using Apple", self.cfg.asr.engine));
                        self.asr = Some(b);
                    }
                    Err(e2) => {
                        error!("no ASR backend available: primary={e}; apple={e2}");
                        self.last_error = Some(format!("No ASR backend: {e}"));
                    }
                }
            }
        }
    }

    fn sync_menu(&self) {
        let ax_ok = HotkeyHandle::check_accessibility();
        let has_tap = self.hotkey.lock().map(|hk| hk.has_cg_tap()).unwrap_or(false);
        let needs_ax = !ax_ok || !has_tap;

        let (code, label) = if let Some(dl) = &self.downloading {
            (3, dl.clone())
        } else if !self.enabled {
            (4, "Cadent — Paused".to_string())
        } else if let Some(err) = &self.last_error {
            (5, format!("Error: {}", &err[..err.len().min(42)]))
        } else {
            match self.state {
                RunState::Idle => (
                    if needs_ax { 5 } else { 0 },
                    if needs_ax {
                        "Cadent — Ready (clipboard mode)".into()
                    } else {
                        "Cadent — Ready".into()
                    },
                ),
                RunState::Recording => (1, "Recording".into()),
                RunState::Latched => (
                    2,
                    if self.cfg.hotkey.is_toggle_mode() {
                        "Recording (toggle)".into()
                    } else {
                        "Recording (hands-free)".into()
                    },
                ),
                RunState::Working => (3, "Transcribing".into()),
            }
        };
        let asr_name = self.asr.as_ref().map(|a| a.name()).unwrap_or("none");
        let stats_str = self
            .history
            .as_ref()
            .map(|h| {
                let s = h.stats();
                format!(
                    "{} dictations · {} words · {:.0}ms avg",
                    s.sessions, s.total_words, s.avg_latency_ms
                )
            })
            .unwrap_or_else(|| "0 dictations".into());

        let trig_spec = self.cfg.hotkey.primary_trigger();
        let trig_label = format_trigger_label(&trig_spec);

        let c_label = to_cstring(&label);
        let c_trig_spec = to_cstring(&trig_spec);
        let c_trig_label = to_cstring(&trig_label);
        let c_asr = to_cstring(asr_name);
        let c_stats = to_cstring(&stats_str);
        unsafe {
            ff_menubar_update(
                code,
                c_label.as_ptr(),
                if self.enabled { 1 } else { 0 },
                if self.cfg.llm.enabled { 1 } else { 0 },
                if needs_ax { 1 } else { 0 },
                self.cfg.hotkey.mode_code(),
                c_trig_spec.as_ptr(),
                c_trig_label.as_ptr(),
                c_asr.as_ptr(),
                self.cfg.overlay.position_code(),
                c_stats.as_ptr(),
            );
        }
    }

    fn run(&mut self, rx: Receiver<EngineCmd>) {
        // 15ms poll tick while recording (feeds ASR smoothly), 500ms housekeeping when idle
        let fast_tick = tick(Duration::from_millis(15));
        let slow_tick = tick(Duration::from_secs(2));

        loop {
            select! {
                recv(rx) -> msg => {
                    match msg {
                        Ok(cmd) => {
                            if !self.handle_cmd(cmd) {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                recv(fast_tick) -> _ => {
                    self.on_fast_tick();
                }
                recv(slow_tick) -> _ => {
                    self.on_slow_tick();
                }
            }
        }
        // Cleanly release CoreAudio, Metal LLM (prevents ggml_metal_rsets_free abort on exit), and ASR
        self.audio.close_stream();
        self.llm.shutdown();
        self.asr = None;
        unsafe { ff_app_stop() };
    }

    fn handle_cmd(&mut self, cmd: EngineCmd) -> bool {
        match cmd {
            EngineCmd::Hotkey(ev) => self.handle_hotkey(ev),
            EngineCmd::OpenDashboard(tab) => {
                self.push_dashboard_state();
                unsafe { ff_dashboard_show(tab) };
            }
            EngineCmd::DashRefresh { query, app_filter } => {
                self.dash_query = query;
                self.dash_app_filter = app_filter;
                self.push_dashboard_state();
            }
            EngineCmd::DashCopyText(text) => {
                if !text.is_empty() {
                    inject::copy_to_clipboard(&text);
                    show_toast("Copied to clipboard", "", 1.2);
                }
            }
            EngineCmd::DashDeleteEntry(id) => {
                if let Some(h) = &self.history {
                    let _ = h.delete_entry(id);
                }
                self.sync_menu();
                self.push_dashboard_state();
            }
            EngineCmd::DashClearHistory => {
                if let Some(h) = &self.history {
                    let _ = h.clear_all();
                }
                self.sync_menu();
                self.push_dashboard_state();
                show_toast("History cleared", "", 1.4);
            }
            EngineCmd::DashExportHistory => {
                if let Some(h) = &self.history {
                    let out_path = dirs::desktop_dir()
                        .unwrap_or_else(data_dir)
                        .join("cadent-history.json");
                    match h.export_json(&out_path) {
                        Ok(n) => {
                            show_toast(
                                "Exported history",
                                &format!("{n} entries -> {}", out_path.file_name().unwrap_or_default().to_string_lossy()),
                                2.4,
                            );
                            let _ = std::process::Command::new("open").arg("-R").arg(&out_path).spawn();
                        }
                        Err(e) => show_toast("Export failed", &e.to_string(), 2.5),
                    }
                }
            }
            EngineCmd::DashAddDict { from, to } => {
                let f = from.trim().to_string();
                let t = to.trim().to_string();
                if !f.is_empty() && !t.is_empty() {
                    self.cfg.dictionary.retain(|d| !d.from.eq_ignore_ascii_case(&f));
                    self.cfg.dictionary.push(DictEntry { from: f, to: t });
                    let _ = self.cfg.save_to(&self.cfg_path);
                    self.pipeline = FastPipeline::from_config(&self.cfg);
                    self.llm.update_config(&self.cfg);
                    self.push_dashboard_state();
                }
            }
            EngineCmd::DashRemoveDict(from) => {
                self.cfg.dictionary.retain(|d| !d.from.eq_ignore_ascii_case(from.trim()));
                let _ = self.cfg.save_to(&self.cfg_path);
                self.pipeline = FastPipeline::from_config(&self.cfg);
                self.llm.update_config(&self.cfg);
                self.push_dashboard_state();
            }
            EngineCmd::DashAddSnippet { trigger, expansion } => {
                let k = trigger.trim().to_string();
                let v = expansion.trim().to_string();
                if !k.is_empty() && !v.is_empty() {
                    self.cfg.snippets.insert(k, v);
                    let _ = self.cfg.save_to(&self.cfg_path);
                    self.pipeline = FastPipeline::from_config(&self.cfg);
                    self.push_dashboard_state();
                }
            }
            EngineCmd::DashRemoveSnippet(trigger) => {
                self.cfg.snippets.remove(trigger.trim());
                let _ = self.cfg.save_to(&self.cfg_path);
                self.pipeline = FastPipeline::from_config(&self.cfg);
                self.push_dashboard_state();
            }
            EngineCmd::DashSetBool { key, value } => {
                match key.as_str() {
                    "llm_enabled" => {
                        self.cfg.llm.enabled = value;
                        self.llm.update_config(&self.cfg);
                        if value && self.llm.is_model_available() {
                            let _ = self.llm.ensure_loaded();
                        }
                    }
                    "auto_app_profiles" => self.cfg.style.auto_app_profiles = value,
                    "voice_transform" => self.cfg.output.voice_transform = value,
                    "live_preview" => self.cfg.overlay.live_preview = value,
                    _ => {}
                }
                let _ = self.cfg.save_to(&self.cfg_path);
                self.sync_menu();
                self.push_dashboard_state();
            }
            EngineCmd::DashSetString { key, value } => {
                match key.as_str() {
                    "asr_engine" => {
                        if self.state == RunState::Idle {
                            self.cfg.asr.engine = value;
                            self.load_asr();
                        }
                    }
                    "llm_model" => {
                        if self.state == RunState::Idle {
                            self.cfg.llm.model_path = value;
                            self.cfg.llm.enabled = true;
                            self.llm.update_config(&self.cfg);
                            if self.llm.is_model_available() {
                                let _ = self.llm.ensure_loaded();
                            }
                        }
                    }
                    "llm_mode" => {
                        self.cfg.llm.mode = value;
                        self.llm.update_config(&self.cfg);
                    }
                    "style_preset" => {
                        self.cfg.style.preset = value;
                        self.pipeline = FastPipeline::from_config(&self.cfg);
                    }
                    "hotkey_mode" => {
                        self.cfg.hotkey.mode = value;
                        if let Ok(hk) = self.hotkey.lock() {
                            hk.update_config(&self.cfg.hotkey);
                        }
                    }
                    "theme" => {
                        self.cfg.overlay.theme = match value.as_str() {
                            "light" => "light".into(),
                            "dark" => "dark".into(),
                            _ => "system".into(),
                        };
                        unsafe { ff_theme_set(self.cfg.overlay.theme_code()) };
                    }
                    _ => {}
                }
                let _ = self.cfg.save_to(&self.cfg_path);
                self.sync_menu();
                self.sync_models_menu();
                self.push_dashboard_state();
            }
            EngineCmd::HotkeyReady => {
                let trig = format_trigger_label(&self.cfg.hotkey.primary_trigger());
                let mode_str = if self.cfg.hotkey.is_toggle_mode() {
                    "toggle"
                } else {
                    "push to talk"
                };
                show_toast("Cadent ready", &format!("{trig} · {mode_str}"), 2.2);
                self.sync_menu();
                self.push_dashboard_state();
            }
            EngineCmd::OpenAccessibility => {
                unsafe {
                    ff_accessibility_trusted(1);
                    ff_open_accessibility_settings();
                }
            }
            EngineCmd::ToggleListening => {
                self.enabled = !self.enabled;
                if !self.enabled {
                    self.cancel_recording();
                    self.audio.close_stream();
                }
                self.sync_menu();
            }
            EngineCmd::ToggleLlm => {
                self.cfg.llm.enabled = !self.cfg.llm.enabled;
                let _ = self.cfg.save_to(&self.cfg_path);
                self.llm.update_config(&self.cfg);
                if self.cfg.llm.enabled && self.llm.is_model_available() {
                    let _ = self.llm.ensure_loaded();
                }
                show_toast(
                    if self.cfg.llm.enabled { "AI reformatting on" } else { "AI reformatting off" },
                    &self.cfg.llm.model_path,
                    1.5,
                );
                self.sync_menu();
            }
            EngineCmd::PickHotkeyMode(mode) => {
                self.cfg.hotkey.mode = if mode == 1 {
                    "toggle".into()
                } else {
                    "push_to_talk".into()
                };
                let _ = self.cfg.save_to(&self.cfg_path);
                if let Ok(hk) = self.hotkey.lock() {
                    hk.update_config(&self.cfg.hotkey);
                }
                let trig = format_trigger_label(&self.cfg.hotkey.primary_trigger());
                show_toast(
                    if mode == 1 { "Toggle mode" } else { "Push to talk" },
                    &format!(
                        "{trig} · {}",
                        if mode == 1 {
                            "press to start or stop"
                        } else {
                            "hold to speak"
                        }
                    ),
                    1.8,
                );
                self.sync_menu();
            }
            EngineCmd::PickTrigger(spec) => {
                self.cfg.hotkey.triggers = vec![spec.clone()];
                let _ = self.cfg.save_to(&self.cfg_path);
                if let Ok(hk) = self.hotkey.lock() {
                    hk.update_config(&self.cfg.hotkey);
                }
                let label = format_trigger_label(&spec);
                let mode_str = if self.cfg.hotkey.is_toggle_mode() {
                    "toggle"
                } else {
                    "push to talk"
                };
                show_toast("Trigger key", &format!("{label} · {mode_str}"), 1.8);
                self.sync_menu();
            }
            EngineCmd::RecordTrigger => {
                if self.state != RunState::Idle {
                    self.cancel_recording();
                }
                if let Ok(hk) = self.hotkey.lock() {
                    hk.start_key_capture();
                }
                show_toast("Press any key", "Modifier, shortcut, or Escape to cancel", 8.0);
            }
            EngineCmd::PickAsr(name) => {
                if self.state == RunState::Idle {
                    self.cfg.asr.engine = name;
                    let _ = self.cfg.save_to(&self.cfg_path);
                    self.load_asr();
                    show_toast("Speech engine", self.asr.as_ref().map(|a| a.name()).unwrap_or("none"), 1.5);
                    self.sync_menu();
                }
            }
            EngineCmd::PickLlmModel(filename) => {
                if self.state == RunState::Idle {
                    self.cfg.llm.model_path = filename.clone();
                    self.cfg.llm.enabled = true;
                    let _ = self.cfg.save_to(&self.cfg_path);
                    self.llm.update_config(&self.cfg);
                    if self.llm.is_model_available() {
                        if let Err(e) = self.llm.ensure_loaded() {
                            warn!("LLM reload failed: {e}");
                            show_toast("Model load failed", &e.to_string(), 3.0);
                        } else {
                            show_toast("LLM model", &filename, 1.8);
                        }
                    }
                    self.sync_menu();
                    self.sync_models_menu();
                }
            }
            EngineCmd::DownloadPreset(preset_id) => {
                if self.downloading.is_some() {
                    show_toast("Download in progress", self.downloading.as_deref().unwrap_or(""), 1.8);
                    return true;
                }
                let status = format!("Downloading {preset_id}…");
                self.downloading = Some(status.clone());
                show_toast("Downloading models", &preset_id, 2.4);
                self.sync_menu();
                self.sync_models_menu();

                let tx = self.cmd_tx.clone();
                std::thread::Builder::new()
                    .name("cadent-model-dl".into())
                    .spawn(move || {
                        let res = models::download_preset(&preset_id, |msg| {
                            let _ = tx.try_send(EngineCmd::DownloadProgress(msg));
                        });
                        let _ = tx.send(EngineCmd::DownloadFinished(
                            res.map_err(|e| e.to_string()),
                        ));
                    })
                    .ok();
            }
            EngineCmd::DownloadProgress(msg) => {
                self.downloading = Some(msg);
                self.sync_menu();
                self.sync_models_menu();
            }
            EngineCmd::DownloadFinished(res) => {
                self.downloading = None;
                match res {
                    Ok(out) => {
                        let mut reload_asr = false;
                        let mut reload_llm = false;
                        if let Some(asr) = out.activate_asr {
                            self.cfg.asr.engine = asr;
                            reload_asr = true;
                        }
                        if let Some(llm) = out.activate_llm {
                            self.cfg.llm.model_path = llm;
                            self.cfg.llm.enabled = true;
                            reload_llm = true;
                        }
                        let _ = self.cfg.save_to(&self.cfg_path);
                        if reload_asr && self.state == RunState::Idle {
                            self.load_asr();
                        }
                        if reload_llm {
                            self.llm.update_config(&self.cfg);
                            if let Err(e) = self.llm.ensure_loaded() {
                                warn!("downloaded LLM load failed: {e}");
                            }
                        }
                        info!("model preset downloaded & activated: {}", out.preset_id);
                        show_toast("Model ready", &out.label, 2.5);
                    }
                    Err(e) => {
                        error!("model download failed: {e}");
                        show_toast("Download failed", &e, 3.5);
                    }
                }
                self.sync_menu();
                self.sync_models_menu();
                self.push_dashboard_state();
            }
            EngineCmd::OpenModelsDir => {
                let dir = models_dir();
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::process::Command::new("open").arg(&dir).spawn();
            }
            EngineCmd::PickPosition(pos) => {
                self.cfg.overlay.position = match pos {
                    1 => "left",
                    2 => "right",
                    _ => "bottom",
                }
                .into();
                let _ = self.cfg.save_to(&self.cfg_path);
                unsafe { ff_overlay_set_position(pos) };
                self.sync_menu();
            }
            EngineCmd::CopyLast => {
                if !self.last_text.is_empty() {
                    inject::copy_to_clipboard(&self.last_text);
                    show_toast("Copied last dictation", "", 1.2);
                }
            }
            EngineCmd::EditConfig => {
                let _ = std::process::Command::new("open")
                    .arg("-t")
                    .arg(&self.cfg_path)
                    .spawn();
            }
            EngineCmd::ReloadConfig => {
                match Config::load_from(&self.cfg_path) {
                    Ok(new_cfg) => {
                        let asr_changed = new_cfg.asr.engine != self.cfg.asr.engine
                            || new_cfg.asr.parakeet_model_dir != self.cfg.asr.parakeet_model_dir
                            || new_cfg.asr.nemotron_model_dir != self.cfg.asr.nemotron_model_dir
                            || new_cfg.asr.locale != self.cfg.asr.locale
                            || new_cfg.asr.vad_clause_streaming != self.cfg.asr.vad_clause_streaming;
                        self.cfg = new_cfg;
                        self.pipeline = FastPipeline::from_config(&self.cfg);
                        self.audio.update_config(self.cfg.audio.clone());
                        self.llm.update_config(&self.cfg);
                        unsafe {
                            ff_overlay_set_position(self.cfg.overlay.position_code());
                            ff_theme_set(self.cfg.overlay.theme_code());
                        };
                        if let Ok(hk) = self.hotkey.lock() {
                            hk.update_config(&self.cfg.hotkey);
                        }
                        if asr_changed {
                            self.load_asr();
                        }
                        show_toast("Config reloaded", "", 1.4);
                        self.sync_menu();
                        self.sync_models_menu();
                        self.push_dashboard_state();
                    }
                    Err(e) => {
                        warn!("config reload failed: {e}");
                        show_toast("Config error", &e.to_string(), 3.0);
                    }
                }
            }
            EngineCmd::OverlayStop => {
                if self.state == RunState::Latched {
                    if let Ok(hk) = self.hotkey.lock() {
                        hk.cancel_latch();
                    }
                    self.finish_recording();
                }
            }
            EngineCmd::OverlayCancel => {
                if let Ok(hk) = self.hotkey.lock() {
                    hk.cancel_latch();
                }
                self.cancel_recording();
            }
            EngineCmd::OverlayCopy(text) => {
                inject::copy_to_clipboard(&text);
                show_toast("Copied", "", 1.1);
            }
            EngineCmd::Quit => return false,
        }
        true
    }

    fn handle_hotkey(&mut self, ev: HotkeyEvent) {
        match ev {
            HotkeyEvent::Captured(spec) => {
                self.cfg.hotkey.triggers = vec![spec.clone()];
                let _ = self.cfg.save_to(&self.cfg_path);
                if let Ok(hk) = self.hotkey.lock() {
                    hk.update_config(&self.cfg.hotkey);
                }
                let label = format_trigger_label(&spec);
                let mode_str = if self.cfg.hotkey.is_toggle_mode() {
                    "toggle"
                } else {
                    "push to talk"
                };
                show_toast("Trigger key updated", &format!("{label} · {mode_str}"), 2.0);
                self.sync_menu();
                return;
            }
            HotkeyEvent::CaptureCancelled => {
                show_toast("Key capture cancelled", "", 1.2);
                return;
            }
            _ => {}
        }
        if !self.enabled {
            return;
        }
        match ev {
            HotkeyEvent::Press => {
                if self.state != RunState::Idle {
                    return;
                }
                self.start_recording();
            }
            HotkeyEvent::Latch => {
                if self.state == RunState::Recording {
                    self.state = RunState::Latched;
                    unsafe { ff_overlay_show_latched() };
                    self.sync_menu();
                }
            }
            HotkeyEvent::Release { held_ms } => {
                if self.state == RunState::Recording {
                    tracing::debug!("hotkey released after {held_ms}ms");
                    self.finish_recording();
                }
            }
            HotkeyEvent::LatchStop => {
                if self.state == RunState::Latched {
                    self.finish_recording();
                }
            }
            HotkeyEvent::DiscardShort => {
                if self.state == RunState::Recording {
                    self.cancel_recording();
                }
            }
            HotkeyEvent::Cancel => {
                if self.state != RunState::Idle {
                    self.cancel_recording();
                }
            }
            HotkeyEvent::Captured(_) | HotkeyEvent::CaptureCancelled => {}
        }
    }

    fn start_recording(&mut self) {
        if self.asr.is_none() {
            show_toast("No speech engine", self.last_error.as_deref().unwrap_or(""), 2.5);
            return;
        }
        self.state = RunState::Recording;
        self.started_at = Some(Instant::now());
        self.audio_samples_this_press = 0;
        self.latest_ctx = ScreenContext::default();
        self.last_overlay_partial.clear();
        unsafe { ff_overlay_show_recording() };

        // Start screen context read in parallel (time-boxed to <= 40ms)
        let ctx_cfg = self.cfg.context.clone();
        let known = self.cfg.known_terms();
        let (tx, rx) = crossbeam_channel::bounded(1);
        std::thread::Builder::new()
            .name("cadent-ctx-gather".into())
            .spawn(move || {
                let _ = tx.send(context::gather_context(&ctx_cfg, &known));
            })
            .ok();
        self.pending_ctx_rx = Some(rx);

        // Pre-snapshot clipboard off the critical path while the user speaks (0ms at key-up)
        self.pre_snap = None;
        self.pending_clip_rx = if self.cfg.output.restore_clipboard {
            Some(inject::spawn_presnapshot())
        } else {
            None
        };

        // Open ASR session & reset streaming LLM sentence pipeline
        self.llm.start_session();
        if let Some(asr) = self.asr.as_mut() {
            if let Err(e) = asr.start_session(&[], true) {
                error!("ASR start_session failed: {e}");
                self.state = RunState::Idle;
                unsafe { ff_overlay_hide() };
                show_toast("ASR error", &e.to_string(), 2.5);
                return;
            }
        }

        // Start CoreAudio capture (0ms if warm + pre-roll!)
        match self.audio.start_recording() {
            Ok(preroll) => {
                if !preroll.is_empty() {
                    self.audio_samples_this_press += preroll.len();
                    if let Some(asr) = self.asr.as_mut() {
                        asr.push_audio(&preroll);
                    }
                }
            }
            Err(e) => {
                error!("CoreAudio start failed: {e}");
                if let Some(asr) = self.asr.as_mut() {
                    asr.cancel_session();
                }
                self.state = RunState::Idle;
                unsafe { ff_overlay_hide() };
                show_toast("Microphone error", &e.to_string(), 2.5);
                return;
            }
        }
        self.sync_menu();
    }

    fn on_fast_tick(&mut self) {
        if self.state != RunState::Recording && self.state != RunState::Latched {
            if self.state == RunState::Idle {
                self.audio.poll_idle();
            }
            return;
        }
        // Apply screen context the instant the async AX read finishes
        if let Some(rx) = &self.pending_ctx_rx {
            if let Ok(ctx) = rx.try_recv() {
                if let Some(asr) = self.asr.as_mut() {
                    asr.apply_context(&ctx.hints);
                }
                // Feed compact app + screen identifier context after pinned KV prefix (0ms re-prefill via LCP!)
                let mut ctx_parts: Vec<String> = Vec::new();
                if !ctx.app.is_empty() {
                    let profile = classify_app(&ctx.app);
                    let mode_tag = match profile {
                        AppProfile::Code => "code",
                        AppProfile::Chat => "chat",
                        AppProfile::Prose => "prose",
                    };
                    ctx_parts.push(format!("App: {} ({mode_tag})", ctx.app));
                }
                let screen_terms: Vec<&str> = ctx
                    .hints
                    .iter()
                    .filter(|h| {
                        h.contains('_')
                            || h.chars().skip(1).any(|c| c.is_uppercase())
                            || h.contains(' ')
                    })
                    .take(12)
                    .map(|s| s.as_str())
                    .collect();
                if !screen_terms.is_empty() {
                    ctx_parts.push(format!("Screen terms: {}", screen_terms.join(", ")));
                }
                if !ctx_parts.is_empty() {
                    self.llm
                        .set_session_context(format!("[{}]\n", ctx_parts.join(" | ")));
                }
                self.latest_ctx = ctx;
                self.pending_ctx_rx = None;
            }
        }
        // Harvest pre-captured clipboard snapshot off the critical path
        if let Some(rx) = &self.pending_clip_rx {
            if let Ok(snap) = rx.try_recv() {
                self.pre_snap = Some(snap);
                self.pending_clip_rx = None;
            }
        }
        // Drain newly captured 16kHz audio straight into ASR backend
        self.audio_poll_buf.clear();
        self.audio.poll_samples(&mut self.audio_poll_buf);
        if !self.audio_poll_buf.is_empty() {
            self.audio_samples_this_press += self.audio_poll_buf.len();
            if let Some(asr) = self.asr.as_mut() {
                asr.push_audio(&self.audio_poll_buf);
                if let Some(partial) = asr.current_partial() {
                    if self.cfg.overlay.live_preview && partial != self.last_overlay_partial {
                        self.last_overlay_partial = partial.clone();
                        let cp = to_cstring(&partial);
                        unsafe { ff_overlay_set_partial(cp.as_ptr()) };
                    }
                    let mut all_terms = self.cfg.known_terms();
                    for h in &self.latest_ctx.hints {
                        if !all_terms.iter().any(|k| k.eq_ignore_ascii_case(h)) {
                            all_terms.push(h.clone());
                        }
                    }
                    self.llm.poll_partial(&partial, &self.pipeline, &all_terms);
                }
            }
        }
        // Safety cap on max dictation length
        if let Some(started) = self.started_at {
            if started.elapsed() >= Duration::from_secs(self.cfg.audio.max_seconds) {
                warn!("dictation hit {}s cap, stopping", self.cfg.audio.max_seconds);
                self.finish_recording();
            }
        }
    }

    fn on_slow_tick(&mut self) {
        // Automatically attach CGEventTap(Default) on main RunLoop the instant Accessibility is granted
        let has_tap = self.hotkey.lock().map(|hk| hk.has_cg_tap()).unwrap_or(false);
        if !has_tap && HotkeyHandle::check_accessibility() {
            let ctx = Box::new(TapAttachCtx {
                hotkey: Arc::clone(&self.hotkey),
                cmd_tx: self.cmd_tx.clone(),
            });
            unsafe {
                ff_dispatch_main(attach_cg_tap_on_main, Box::into_raw(ctx) as *mut std::ffi::c_void);
            }
        }
        if self.state != RunState::Idle {
            return;
        }
        self.audio.maybe_close_idle();
        self.llm.maybe_unload_idle();
    }

    fn cancel_recording(&mut self) {
        let mut discard = Vec::new();
        self.audio.stop_recording(&mut discard);
        if let Some(asr) = self.asr.as_mut() {
            asr.cancel_session();
        }
        self.llm.cancel_session();
        self.pending_ctx_rx = None;
        self.pending_clip_rx = None;
        self.pre_snap = None;
        self.state = RunState::Idle;
        unsafe { ff_overlay_hide() };
        self.sync_menu();
    }

    fn finish_recording(&mut self) {
        let t_release = Instant::now();
        self.state = RunState::Working;
        unsafe { ff_overlay_show_working() };

        // Grab final audio frames (0ms — never closes CoreAudio!)
        self.audio_poll_buf.clear();
        self.audio.stop_recording(&mut self.audio_poll_buf);
        if !self.audio_poll_buf.is_empty() {
            self.audio_samples_this_press += self.audio_poll_buf.len();
            if let Some(asr) = self.asr.as_mut() {
                asr.push_audio(&self.audio_poll_buf);
            }
        }

        // Harvest context if it finished
        if let Some(rx) = self.pending_ctx_rx.take() {
            if let Ok(ctx) = rx.try_recv() {
                self.latest_ctx = ctx;
            }
        }
        let app_name = if self.latest_ctx.app.is_empty() {
            crate::ffi::frontmost_app_name()
        } else {
            self.latest_ctx.app.clone()
        };

        let audio_ms = (self.audio_samples_this_press as f64 / TARGET_SAMPLE_RATE as f64) * 1000.0;
        let asr_out = match self.asr.as_mut() {
            Some(asr) => match asr.finish_session() {
                Ok(o) => o,
                Err(e) => {
                    error!("ASR finish failed: {e}");
                    self.state = RunState::Idle;
                    unsafe { ff_overlay_hide() };
                    show_toast("Transcription failed", &e.to_string(), 2.5);
                    self.sync_menu();
                    return;
                }
            },
            None => {
                self.state = RunState::Idle;
                unsafe { ff_overlay_hide() };
                self.sync_menu();
                return;
            }
        };

        if asr_out.silent || asr_out.text.trim().is_empty() {
            self.state = RunState::Idle;
            show_toast("Nothing heard", "", 1.0);
            self.sync_menu();
            return;
        }

        // Harvest pre-captured clipboard snapshot if it finished during speech
        if let Some(rx) = self.pending_clip_rx.take() {
            if let Ok(snap) = rx.try_recv() {
                self.pre_snap = Some(snap);
            }
        }
        let pre_snap = self.pre_snap.take();

        // Single-IPC probe of focused element (gives us target, caret context, AND selected text for Edit-by-Voice!)
        let ax_trusted = HotkeyHandle::check_accessibility();
        let target = context::probe_focused_target(&app_name, self.cfg.output.prefer_ax_insert, 64);

        let mut all_terms = self.cfg.known_terms();
        for h in &self.latest_ctx.hints {
            if !all_terms.iter().any(|k| k.eq_ignore_ascii_case(h)) {
                all_terms.push(h.clone());
            }
        }

        // Per-app adaptive profile (Code / Chat / Prose)
        let app_profile = classify_app(&app_name);
        let (effective_preset, code_mode) = if self.cfg.style.auto_app_profiles {
            match app_profile {
                AppProfile::Code => ("formal", true),
                AppProfile::Chat => ("casual", false),
                AppProfile::Prose => (self.cfg.style.preset.as_str(), false),
            }
        } else {
            (self.cfg.style.preset.as_str(), false)
        };

        // Check Edit-by-Voice ("Voice Transform"): user highlighted text >= 3 words and spoke an edit command
        let mut mode_tag = "dictation";
        let (after_llm, llm_ms, llm_used, piped_sents) = if self.cfg.output.voice_transform
            && self.cfg.llm.enabled
            && self.llm.is_model_available()
            && target
                .selected_text
                .as_deref()
                .is_some_and(|sel| is_transform_instruction(&asr_out.text, sel))
        {
            let sel = target.selected_text.as_deref().unwrap_or("");
            let inst = self.pipeline.prepare(&asr_out.text, &all_terms);
            match self.llm.transform_selection(sel, &inst) {
                Ok(m) if !m.text.trim().is_empty() => {
                    mode_tag = "transform";
                    (m.text, m.total_ms, true, 0)
                }
                Ok(_) => (self.pipeline.prepare(&asr_out.text, &all_terms), 0.0, false, 0),
                Err(e) => {
                    warn!("voice transform error: {e}");
                    (self.pipeline.prepare(&asr_out.text, &all_terms), 0.0, false, 0)
                }
            }
        } else {
            // Streaming sentence-pipelined + KV-pinned speculative Metal LLM cleanup
            match self.llm.finish_clean(&asr_out.text, &self.pipeline, &all_terms) {
                Ok((txt, ms, used, piped)) => {
                    let cleaned = if !used {
                        self.pipeline.clean_short_fast(&txt)
                    } else {
                        txt
                    };
                    (cleaned, ms, used, piped)
                }
                Err(e) => {
                    warn!("LLM pipeline error: {e}");
                    let prep = self.pipeline.prepare(&asr_out.text, &all_terms);
                    (self.pipeline.clean_short_fast(&prep), 0.0, false, 0)
                }
            }
        };

        if after_llm.is_empty() {
            self.state = RunState::Idle;
            unsafe { ff_overlay_hide() };
            self.sync_menu();
            return;
        }

        let final_text = if mode_tag == "transform" {
            self.pipeline.finish_with_style(&after_llm, "formal", &all_terms, false)
        } else {
            self.pipeline
                .finish_with_style(&after_llm, effective_preset, &all_terms, code_mode)
        };
        if final_text.is_empty() {
            self.state = RunState::Idle;
            unsafe { ff_overlay_hide() };
            self.sync_menu();
            return;
        }

        if target.no_text_target || !ax_trusted {
            // No text box focused (or Accessibility not enabled): copy automatically to clipboard (~0.11ms)
            let delivery = if target.no_text_target {
                inject::deliver_fast(&target, &final_text, &self.cfg.output, &all_terms, None)
            } else {
                let t0 = Instant::now();
                inject::copy_to_clipboard(&final_text);
                inject::DeliveryReport {
                    inserted: final_text.clone(),
                    method: DeliveryMethod::AutoClipboard,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            };
            let total_ms = t_release.elapsed().as_secs_f64() * 1000.0;
            self.last_text = final_text.clone();
            if let Some(h) = &self.history {
                let _ = h.record(
                    &asr_out.text,
                    &final_text,
                    audio_ms,
                    asr_out.finalize_ms,
                    llm_ms,
                    delivery.elapsed_ms,
                    total_ms,
                    &asr_out.engine,
                    &app_name,
                    llm_used,
                    mode_tag,
                    effective_preset,
                );
            }
            let preview: String = if !ax_trusted {
                "Enable Accessibility for auto-paste".into()
            } else if final_text.chars().count() > 38 {
                format!("{}…", final_text.chars().take(37).collect::<String>())
            } else {
                final_text.clone()
            };
            show_toast("Copied to clipboard", &preview, 2.4);
            info!(
                "CADENT {} words ({} chars) | total {:.1}ms (asr {:.1}ms, llm {:.1}ms{}{}, inject {:.1}ms [Clip], ctx {:.1}ms) | audio {:.1}s | app={} mode={}",
                final_text.split_whitespace().count(),
                delivery.inserted.len(),
                total_ms,
                asr_out.finalize_ms,
                llm_ms,
                if llm_used { "" } else { " skipped" },
                if piped_sents > 0 { format!(" +{piped_sents} piped") } else { String::new() },
                delivery.elapsed_ms,
                self.latest_ctx.elapsed_ms,
                audio_ms / 1000.0,
                app_name,
                mode_tag
            );
            self.state = RunState::Idle;
            self.sync_menu();
            self.push_dashboard_state();
            return;
        }

        // Instant auto-paste / selection replacement (direct AXSelectedText or zero-sleep Cmd+V)
        unsafe { ff_overlay_hide() };
        let delivery = inject::deliver_fast(&target, &final_text, &self.cfg.output, &all_terms, pre_snap);
        let total_ms = t_release.elapsed().as_secs_f64() * 1000.0;

        self.last_text = final_text.clone();
        if let Some(h) = &self.history {
            let _ = h.record(
                &asr_out.text,
                &final_text,
                audio_ms,
                asr_out.finalize_ms,
                llm_ms,
                delivery.elapsed_ms,
                total_ms,
                &asr_out.engine,
                &app_name,
                llm_used,
                mode_tag,
                effective_preset,
            );
        }

        let method_tag = match delivery.method {
            DeliveryMethod::AxDirect => "AX",
            DeliveryMethod::ClipboardPaste => "Paste",
            DeliveryMethod::AutoClipboard => "Clip",
        };
        info!(
            "CADENT {} words ({} chars) | total {:.1}ms (asr {:.1}ms, llm {:.1}ms{}{}, inject {:.1}ms [{}], ctx {:.1}ms) | audio {:.1}s | app={} mode={}",
            final_text.split_whitespace().count(),
            delivery.inserted.len(),
            total_ms,
            asr_out.finalize_ms,
            llm_ms,
            if llm_used { "" } else { " skipped" },
            if piped_sents > 0 { format!(" +{piped_sents} piped") } else { String::new() },
            delivery.elapsed_ms,
            method_tag,
            self.latest_ctx.elapsed_ms,
            audio_ms / 1000.0,
            app_name,
            mode_tag
        );

        self.state = RunState::Idle;
        self.sync_menu();
        self.push_dashboard_state();
    }
}
