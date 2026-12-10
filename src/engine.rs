//! Single-owner Engine actor.
//!
//! ONE thread owns all mutable dictation state (Idle / Recording / Latched / Processing),
//! audio capture, ASR session, LLM manager, and history DB. Hotkeys, menu bar clicks, and
//! overlay buttons ONLY send lightweight `EngineCmd` messages over a lock-free channel.
//! Result: zero race conditions, zero stale-worker overwrites, live config & hotkey reloads.

use crate::asr::{AsrBackend, build_asr_backend};
use crate::audio::{AudioCapture, TARGET_SAMPLE_RATE};
use crate::config::{Config, data_dir, discover_gguf_paths, models_dir};
use crate::context::{self, ScreenContext};
use crate::ffi::{
    FFMenuCallbacks, ff_accessibility_trusted, ff_app_stop, ff_dispatch_main, ff_menubar_init,
    ff_menubar_set_models, ff_menubar_update, ff_open_accessibility_settings, ff_overlay_hide,
    ff_overlay_init, ff_overlay_set_position, ff_overlay_show_latched, ff_overlay_show_recording,
    ff_overlay_show_working, show_toast, to_cstring,
};
use crate::history::History;
use crate::hotkey::{HotkeyEvent, HotkeyHandle, format_trigger_label};
use crate::inject::{self, DeliveryMethod};
use crate::llm::StreamingLlmPipeline;
use crate::models::{self, DownloadOutcome};
use crate::pipeline::FastPipeline;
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

pub fn run_app(cfg: Config, cfg_path: PathBuf) -> anyhow::Result<()> {
    unsafe { crate::ffi::ff_app_init() };

    let (cmd_tx, cmd_rx) = unbounded::<EngineCmd>();
    let _ = CMD_TX.set(cmd_tx.clone());

    // Install menu bar and floating pill on main thread
    let cbs = FFMenuCallbacks {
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
    unsafe {
        ff_menubar_init(&cbs);
        ff_overlay_init(Some(cb_overlay_stop), Some(cb_overlay_cancel), Some(cb_overlay_copy));
        ff_overlay_set_position(cfg.overlay.position_code());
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
        actor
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
            EngineCmd::HotkeyReady => {
                let trig = format_trigger_label(&self.cfg.hotkey.primary_trigger());
                let mode_str = if self.cfg.hotkey.is_toggle_mode() {
                    "toggle"
                } else {
                    "push to talk"
                };
                show_toast("Cadent ready", &format!("{trig} · {mode_str}"), 2.2);
                self.sync_menu();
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
                        unsafe { ff_overlay_set_position(self.cfg.overlay.position_code()) };
                        if let Ok(hk) = self.hotkey.lock() {
                            hk.update_config(&self.cfg.hotkey);
                        }
                        if asr_changed {
                            self.load_asr();
                        }
                        show_toast("Config reloaded", "", 1.4);
                        self.sync_menu();
                        self.sync_models_menu();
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
            return;
        }
        // Apply screen context the instant the async AX read finishes
        if let Some(rx) = &self.pending_ctx_rx {
            if let Ok(ctx) = rx.try_recv() {
                if let Some(asr) = self.asr.as_mut() {
                    asr.apply_context(&ctx.hints);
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
                    let known = self.cfg.known_terms();
                    self.llm.poll_partial(&partial, &self.pipeline, &known);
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

        let known = self.cfg.known_terms();
        // Streaming sentence-pipelined + KV-pinned speculative Metal LLM cleanup
        let (after_llm, llm_ms, llm_used, piped_sents) =
            match self.llm.finish_clean(&asr_out.text, &self.pipeline, &known) {
                Ok(v) => v,
                Err(e) => {
                    warn!("LLM pipeline error: {e}");
                    (self.pipeline.prepare(&asr_out.text, &known), 0.0, false, 0)
                }
            };
        if after_llm.is_empty() {
            self.state = RunState::Idle;
            unsafe { ff_overlay_hide() };
            self.sync_menu();
            return;
        }

        let final_text = self.pipeline.finish(&after_llm);
        if final_text.is_empty() {
            self.state = RunState::Idle;
            unsafe { ff_overlay_hide() };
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

        // Single-IPC probe of focused element: decides instant auto-paste/replace vs. auto-clipboard
        let ax_trusted = HotkeyHandle::check_accessibility();
        let target = context::probe_focused_target(&app_name, self.cfg.output.prefer_ax_insert, 64);

        if target.no_text_target || !ax_trusted {
            // No text box focused (or Accessibility not enabled): copy automatically to clipboard (~0.11ms)
            let delivery = if target.no_text_target {
                inject::deliver_fast(&target, &final_text, &self.cfg.output, &known, None)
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
                "CADENT {} words ({} chars) | total {:.1}ms (asr {:.1}ms, llm {:.1}ms{}{}, inject {:.1}ms [Clip], ctx {:.1}ms) | audio {:.1}s | app={}",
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
                app_name
            );
            self.state = RunState::Idle;
            self.sync_menu();
            return;
        }

        // Instant auto-paste / selection replacement (direct AXSelectedText or zero-sleep Cmd+V)
        unsafe { ff_overlay_hide() };
        let delivery = inject::deliver_fast(&target, &final_text, &self.cfg.output, &known, pre_snap);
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
            );
        }

        let method_tag = match delivery.method {
            DeliveryMethod::AxDirect => "AX",
            DeliveryMethod::ClipboardPaste => "Paste",
            DeliveryMethod::AutoClipboard => "Clip",
        };
        info!(
            "CADENT {} words ({} chars) | total {:.1}ms (asr {:.1}ms, llm {:.1}ms{}{}, inject {:.1}ms [{}], ctx {:.1}ms) | audio {:.1}s | app={}",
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
            app_name
        );

        self.state = RunState::Idle;
        self.sync_menu();
    }
}
