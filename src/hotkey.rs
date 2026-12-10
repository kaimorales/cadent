//! Multi-layer macOS global hotkey engine (zero Swift, zero zombie taps).
//!
//! 1. Carbon RegisterEventHotKey (HIToolbox) for non-modifier keys & shortcuts (F1..F20,
//!    Option+Space, Control+Space, etc.) — fires both press and release globally with
//!    ZERO Accessibility and ZERO Input Monitoring permissions.
//! 2. NSEvent Global + Local FlagsChanged monitor for modifier keys (Fn, Right Option, etc.)
//!    whenever CGEventTap is not attached.
//! 3. CoreGraphics CGEventTap(Default) attached ONLY when AXIsProcessTrusted() is true
//!    (never falls back to a zombie ListenOnly tap), adding Escape-to-cancel, mouse triggers,
//!    and full custom key recording.

use crate::config::HotkeyConfig;
use crate::ffi::{
    ff_accessibility_trusted, ff_hotkeys_clear_carbon, ff_hotkeys_init,
    ff_hotkeys_register_carbon, ff_hotkeys_set_flags_monitor_enabled,
};
use crossbeam_channel::Sender;
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tracing::{info, warn};

// CoreGraphics / CoreFoundation types & constants
type CGEventTapProxy = *mut c_void;
type CGEventRef = *mut c_void;
type CFMachPortRef = *mut c_void;
type CFRunLoopSourceRef = *mut c_void;
type CFRunLoopRef = *mut c_void;
type CFStringRef = *const c_void;
type CGEventMask = u64;
type CGEventFlags = u64;
type CGEventType = u32;

const K_CG_SESSION_EVENT_TAP: u32 = 1;
const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
const K_CG_EVENT_TAP_OPTION_DEFAULT: u32 = 0;

const K_CG_EVENT_KEY_DOWN: CGEventType = 10;
const K_CG_EVENT_KEY_UP: CGEventType = 11;
const K_CG_EVENT_FLAGS_CHANGED: CGEventType = 12;
const K_CG_EVENT_OTHER_MOUSE_DOWN: CGEventType = 25;
const K_CG_EVENT_OTHER_MOUSE_UP: CGEventType = 26;
const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: CGEventType = 0xFFFFFFFE;
const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: CGEventType = 0xFFFFFFFF;

const K_CG_KEYBOARD_EVENT_AUTOREPEAT: u32 = 8;
const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;
const K_CG_MOUSE_EVENT_BUTTON_NUMBER: u32 = 3;
const K_CG_EVENT_SOURCE_UNIX_PROCESS_ID: u32 = 41;

const FLAG_CAPS: u64 = 0x0001_0000;
const FLAG_SHIFT: u64 = 0x0002_0000;
const FLAG_CTRL: u64 = 0x0004_0000;
const FLAG_ALT: u64 = 0x0008_0000;
const FLAG_CMD: u64 = 0x0010_0000;
const FLAG_FN: u64 = 0x0080_0000;
const MOD_MASK: u64 = FLAG_SHIFT | FLAG_CTRL | FLAG_ALT | FLAG_CMD;

const KEY_SPACE: i64 = 49;
const KEY_ESCAPE: i64 = 53;
const KEY_RIGHT_CMD: i64 = 54;
const KEY_LEFT_CMD: i64 = 55;
const KEY_LEFT_SHIFT: i64 = 56;
const KEY_CAPS: i64 = 57;
const KEY_LEFT_ALT: i64 = 58;
const KEY_LEFT_CTRL: i64 = 59;
const KEY_RIGHT_SHIFT: i64 = 60;
const KEY_RIGHT_ALT: i64 = 61;
const KEY_RIGHT_CTRL: i64 = 62;
const KEY_FN: i64 = 63;

const LATCH_GRACE: Duration = Duration::from_millis(250);

type CGEventTapCallBack = extern "C" fn(
    proxy: CGEventTapProxy,
    etype: CGEventType,
    event: CGEventRef,
    user_info: *mut c_void,
) -> CGEventRef;

unsafe extern "C" {
    static kCFRunLoopCommonModes: CFStringRef;

    fn CGEventTapCreate(
        tap: u32,
        place: u32,
        options: u32,
        events_of_interest: CGEventMask,
        callback: CGEventTapCallBack,
        user_info: *mut c_void,
    ) -> CFMachPortRef;
    fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
    fn CGEventGetFlags(event: CGEventRef) -> CGEventFlags;
    fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
    fn CFMachPortCreateRunLoopSource(
        allocator: *const c_void,
        port: CFMachPortRef,
        order: isize,
    ) -> CFRunLoopSourceRef;
    fn CFRunLoopGetCurrent() -> CFRunLoopRef;
    fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
    fn CFRunLoopRemoveSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
    fn CFRelease(cf: *const c_void);
}

#[derive(Debug, Clone)]
pub enum HotkeyEvent {
    Press,
    Release { held_ms: u64 },
    DiscardShort,
    Latch,
    LatchStop,
    Cancel,
    Captured(String),
    CaptureCancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Trigger {
    ModFn,
    ModRAlt,
    ModLAlt,
    ModRCmd,
    ModLCmd,
    ModRCtrl,
    ModLCtrl,
    ModRShift,
    ModLShift,
    ModCaps,
    Mouse(i64),
    Key(i64, u64),
}

fn fkey_code(name: &str) -> Option<i64> {
    match name {
        "f1" => Some(122),
        "f2" => Some(120),
        "f3" => Some(99),
        "f4" => Some(118),
        "f5" => Some(96),
        "f6" => Some(97),
        "f7" => Some(98),
        "f8" => Some(100),
        "f9" => Some(101),
        "f10" => Some(109),
        "f11" => Some(103),
        "f12" => Some(111),
        "f13" => Some(105),
        "f14" => Some(107),
        "f15" => Some(113),
        "f16" => Some(106),
        "f17" => Some(64),
        "f18" => Some(79),
        "f19" => Some(80),
        "f20" => Some(90),
        _ => None,
    }
}

fn fkey_name(code: i64) -> Option<&'static str> {
    match code {
        122 => Some("f1"),
        120 => Some("f2"),
        99 => Some("f3"),
        118 => Some("f4"),
        96 => Some("f5"),
        97 => Some("f6"),
        98 => Some("f7"),
        100 => Some("f8"),
        101 => Some("f9"),
        109 => Some("f10"),
        103 => Some("f11"),
        111 => Some("f12"),
        105 => Some("f13"),
        107 => Some("f14"),
        113 => Some("f15"),
        106 => Some("f16"),
        64 => Some("f17"),
        79 => Some("f18"),
        80 => Some("f19"),
        90 => Some("f20"),
        _ => None,
    }
}

fn keycode_label(code: i64) -> String {
    if let Some(fk) = fkey_name(code) {
        return fk.to_uppercase();
    }
    match code {
        0 => "A".into(),
        1 => "S".into(),
        2 => "D".into(),
        3 => "F".into(),
        4 => "H".into(),
        5 => "G".into(),
        6 => "Z".into(),
        7 => "X".into(),
        8 => "C".into(),
        9 => "V".into(),
        11 => "B".into(),
        12 => "Q".into(),
        13 => "W".into(),
        14 => "E".into(),
        15 => "R".into(),
        16 => "Y".into(),
        17 => "T".into(),
        18 => "1".into(),
        19 => "2".into(),
        20 => "3".into(),
        21 => "4".into(),
        22 => "6".into(),
        23 => "5".into(),
        24 => "=".into(),
        25 => "9".into(),
        26 => "7".into(),
        27 => "-".into(),
        28 => "8".into(),
        29 => "0".into(),
        30 => "]".into(),
        31 => "O".into(),
        32 => "U".into(),
        33 => "[".into(),
        34 => "I".into(),
        35 => "P".into(),
        36 => "Return".into(),
        37 => "L".into(),
        38 => "J".into(),
        39 => "'".into(),
        40 => "K".into(),
        41 => ";".into(),
        42 => "\\".into(),
        43 => ",".into(),
        44 => "/".into(),
        45 => "N".into(),
        46 => "M".into(),
        47 => ".".into(),
        48 => "Tab".into(),
        49 => "Space".into(),
        50 => "`".into(),
        51 => "Delete".into(),
        _ => format!("Key {code}"),
    }
}

pub fn parse_trigger(spec: &str) -> Option<Trigger> {
    let s = spec.trim().to_lowercase();
    match s.as_str() {
        "fn" | "fn_hold" => Some(Trigger::ModFn),
        "ralt" | "ralt_hold" | "roption" => Some(Trigger::ModRAlt),
        "lalt" | "lalt_hold" | "loption" => Some(Trigger::ModLAlt),
        "rcmd" | "rcmd_hold" => Some(Trigger::ModRCmd),
        "lcmd" | "lcmd_hold" => Some(Trigger::ModLCmd),
        "rctrl" | "rctrl_hold" => Some(Trigger::ModRCtrl),
        "lctrl" | "lctrl_hold" => Some(Trigger::ModLCtrl),
        "rshift" | "rshift_hold" => Some(Trigger::ModRShift),
        "lshift" | "lshift_hold" => Some(Trigger::ModLShift),
        "caps" | "capslock" => Some(Trigger::ModCaps),
        "space" => Some(Trigger::Key(KEY_SPACE, 0)),
        "opt+space" | "option+space" | "alt+space" => Some(Trigger::Key(KEY_SPACE, FLAG_ALT)),
        "ctrl+space" | "control+space" => Some(Trigger::Key(KEY_SPACE, FLAG_CTRL)),
        _ if fkey_code(&s).is_some() => Some(Trigger::Key(fkey_code(&s)?, 0)),
        _ if s.starts_with("mouse:") => s[6..].parse::<i64>().ok().map(Trigger::Mouse),
        _ if s.starts_with("key:") => {
            let body = &s[4..];
            if let Some((c, f)) = body.split_once('+') {
                Some(Trigger::Key(c.parse().ok()?, f.parse().ok()?))
            } else {
                Some(Trigger::Key(body.parse().ok()?, 0))
            }
        }
        _ => None,
    }
}

pub fn format_trigger_label(spec: &str) -> String {
    match parse_trigger(spec) {
        Some(Trigger::ModFn) => "Fn".into(),
        Some(Trigger::ModRAlt) => "Right Option".into(),
        Some(Trigger::ModLAlt) => "Left Option".into(),
        Some(Trigger::ModRCmd) => "Right Command".into(),
        Some(Trigger::ModLCmd) => "Left Command".into(),
        Some(Trigger::ModRCtrl) => "Right Control".into(),
        Some(Trigger::ModLCtrl) => "Left Control".into(),
        Some(Trigger::ModRShift) => "Right Shift".into(),
        Some(Trigger::ModLShift) => "Left Shift".into(),
        Some(Trigger::ModCaps) => "Caps Lock".into(),
        Some(Trigger::Mouse(b)) => format!("Mouse {b}"),
        Some(Trigger::Key(code, flags)) => {
            let mut parts: Vec<String> = Vec::new();
            if (flags & FLAG_CTRL) != 0 {
                parts.push("Control".into());
            }
            if (flags & FLAG_ALT) != 0 {
                parts.push("Option".into());
            }
            if (flags & FLAG_SHIFT) != 0 {
                parts.push("Shift".into());
            }
            if (flags & FLAG_CMD) != 0 {
                parts.push("Command".into());
            }
            parts.push(keycode_label(code));
            parts.join(" + ")
        }
        None => spec.to_string(),
    }
}

fn mod_spec_for_keycode(keycode: i64, flags: u64) -> Option<(&'static str, u64)> {
    match keycode {
        KEY_FN => Some(("fn", FLAG_FN)),
        KEY_RIGHT_ALT => Some(("ralt", FLAG_ALT)),
        KEY_LEFT_ALT => Some(("lalt", FLAG_ALT)),
        KEY_RIGHT_CMD => Some(("rcmd", FLAG_CMD)),
        KEY_LEFT_CMD => Some(("lcmd", FLAG_CMD)),
        KEY_RIGHT_CTRL => Some(("rctrl", FLAG_CTRL)),
        KEY_LEFT_CTRL => Some(("lctrl", FLAG_CTRL)),
        KEY_RIGHT_SHIFT => Some(("rshift", FLAG_SHIFT)),
        KEY_LEFT_SHIFT => Some(("lshift", FLAG_SHIFT)),
        KEY_CAPS => Some(("caps", FLAG_CAPS)),
        _ if (flags & FLAG_FN) != 0 => Some(("fn", FLAG_FN)),
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct ModBinding {
    trigger: Trigger,
    mask: u64,
    want_key: Option<i64>,
    is_caps: bool,
    is_toggle: bool,
}

#[derive(Debug, Clone)]
struct TriggerConfigCompiled {
    mods: Vec<ModBinding>,
    buttons: HashSet<i64>,
    keys: Vec<(i64, u64)>,
    toggles: HashSet<Trigger>,
    toggle_mode: bool,
    min_duration: Duration,
    double_tap: Duration,
    hardware_only: bool,
}

impl TriggerConfigCompiled {
    fn from_cfg(cfg: &HotkeyConfig) -> Self {
        let toggle_mode = cfg.is_toggle_mode();
        let explicit_toggles: HashSet<Trigger> = cfg
            .toggle_triggers
            .iter()
            .filter_map(|s| parse_trigger(s))
            .collect();

        let mut mods = Vec::new();
        let mut buttons = HashSet::new();
        let mut keys = Vec::new();
        let mut toggles = explicit_toggles.clone();

        let mut add_trigger = |tr: Trigger, force_toggle: bool| {
            let is_toggle = toggle_mode || force_toggle || explicit_toggles.contains(&tr);
            if is_toggle {
                toggles.insert(tr.clone());
            }
            if mods.iter().any(|m: &ModBinding| m.trigger == tr) {
                return;
            }
            match tr {
                Trigger::ModFn => mods.push(ModBinding {
                    trigger: Trigger::ModFn,
                    mask: FLAG_FN,
                    want_key: None,
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModRAlt => mods.push(ModBinding {
                    trigger: Trigger::ModRAlt,
                    mask: FLAG_ALT,
                    want_key: Some(KEY_RIGHT_ALT),
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModLAlt => mods.push(ModBinding {
                    trigger: Trigger::ModLAlt,
                    mask: FLAG_ALT,
                    want_key: Some(KEY_LEFT_ALT),
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModRCmd => mods.push(ModBinding {
                    trigger: Trigger::ModRCmd,
                    mask: FLAG_CMD,
                    want_key: Some(KEY_RIGHT_CMD),
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModLCmd => mods.push(ModBinding {
                    trigger: Trigger::ModLCmd,
                    mask: FLAG_CMD,
                    want_key: Some(KEY_LEFT_CMD),
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModRCtrl => mods.push(ModBinding {
                    trigger: Trigger::ModRCtrl,
                    mask: FLAG_CTRL,
                    want_key: Some(KEY_RIGHT_CTRL),
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModLCtrl => mods.push(ModBinding {
                    trigger: Trigger::ModLCtrl,
                    mask: FLAG_CTRL,
                    want_key: Some(KEY_LEFT_CTRL),
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModRShift => mods.push(ModBinding {
                    trigger: Trigger::ModRShift,
                    mask: FLAG_SHIFT,
                    want_key: Some(KEY_RIGHT_SHIFT),
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModLShift => mods.push(ModBinding {
                    trigger: Trigger::ModLShift,
                    mask: FLAG_SHIFT,
                    want_key: Some(KEY_LEFT_SHIFT),
                    is_caps: false,
                    is_toggle,
                }),
                Trigger::ModCaps => mods.push(ModBinding {
                    trigger: Trigger::ModCaps,
                    mask: FLAG_CAPS,
                    want_key: Some(KEY_CAPS),
                    is_caps: true,
                    is_toggle,
                }),
                Trigger::Mouse(b) => {
                    buttons.insert(b);
                }
                Trigger::Key(c, f) => {
                    if !keys.contains(&(c, f)) {
                        keys.push((c, f));
                    }
                }
            }
        };

        for t in &cfg.triggers {
            match parse_trigger(t) {
                Some(tr) => add_trigger(tr, false),
                None => warn!("ignoring unknown trigger: {t}"),
            }
        }
        for t in &cfg.toggle_triggers {
            if let Some(tr) = parse_trigger(t) {
                add_trigger(tr, true);
            }
        }

        Self {
            mods,
            buttons,
            keys,
            toggles,
            toggle_mode,
            min_duration: Duration::from_millis(cfg.min_duration_ms),
            double_tap: Duration::from_millis(cfg.double_tap_ms),
            hardware_only: cfg.hardware_only,
        }
    }
}

struct TapState {
    cfg: Arc<RwLock<TriggerConfigCompiled>>,
    tx: Sender<HotkeyEvent>,
    tap_port: CFMachPortRef,
    down: bool,
    active_mod_idx: Option<usize>,
    latched: bool,
    swallow_release: bool,
    down_at: Option<Instant>,
    last_tap_at: Option<Instant>,
    latched_at: Option<Instant>,
    external_cancel_latch: Arc<AtomicBool>,
    capture_next_key: Arc<AtomicBool>,
    pending_capture_mod: Option<&'static str>,
}

/// Main-thread-owned pointer to the active TapState for Carbon / NSEvent callbacks.
static MAIN_STATE_PTR: AtomicPtr<TapState> = AtomicPtr::new(std::ptr::null_mut());

impl TapState {
    fn sync_external_latch(&mut self) {
        if self.external_cancel_latch.swap(false, Ordering::AcqRel) {
            self.latched = false;
            self.down = false;
            self.active_mod_idx = None;
        }
    }

    fn on_toggle_press(&mut self) {
        self.sync_external_latch();
        if self.latched {
            if let Some(at) = self.latched_at {
                if at.elapsed() < LATCH_GRACE {
                    return;
                }
            }
            self.latched = false;
            info!("hotkey: toggle stop");
            let _ = self.tx.try_send(HotkeyEvent::LatchStop);
            return;
        }
        self.latched = true;
        self.latched_at = Some(Instant::now());
        info!("hotkey: toggle start");
        let _ = self.tx.try_send(HotkeyEvent::Press);
        let _ = self.tx.try_send(HotkeyEvent::Latch);
    }

    fn on_press(&mut self) {
        self.sync_external_latch();
        if self.latched {
            if let Some(at) = self.latched_at {
                if at.elapsed() < LATCH_GRACE {
                    self.swallow_release = true;
                    return;
                }
            }
            self.latched = false;
            self.swallow_release = true;
            info!("hotkey: latch stop");
            let _ = self.tx.try_send(HotkeyEvent::LatchStop);
            return;
        }
        self.down = true;
        self.down_at = Some(Instant::now());
        info!("hotkey: press");
        let _ = self.tx.try_send(HotkeyEvent::Press);
    }

    fn on_release(&mut self, min_duration: Duration, double_tap: Duration) {
        self.down = false;
        if self.swallow_release {
            self.swallow_release = false;
            return;
        }
        let now = Instant::now();
        let held = self.down_at.map(|t| now.duration_since(t)).unwrap_or_default();
        if held < min_duration {
            if let Some(prev) = self.last_tap_at {
                if now.duration_since(prev) < double_tap {
                    self.last_tap_at = None;
                    self.latched = true;
                    self.latched_at = Some(now);
                    info!("hotkey: double-tap latch");
                    let _ = self.tx.try_send(HotkeyEvent::Latch);
                    return;
                }
            }
            self.last_tap_at = Some(now);
            let _ = self.tx.try_send(HotkeyEvent::DiscardShort);
            return;
        }
        self.last_tap_at = None;
        info!("hotkey: release ({}ms)", held.as_millis());
        let _ = self.tx.try_send(HotkeyEvent::Release {
            held_ms: held.as_millis() as u64,
        });
    }

    /// Unified modifier flags handler (shared by NSEvent FlagsChanged and CGEventTap).
    fn handle_flags_changed(&mut self, keycode: i64, flags: u64) {
        if self.capture_next_key.load(Ordering::Acquire) {
            if keycode == KEY_CAPS {
                self.pending_capture_mod = None;
                self.capture_next_key.store(false, Ordering::Release);
                let _ = self.tx.try_send(HotkeyEvent::Captured("caps".into()));
                return;
            }
            if let Some((spec, mask)) = mod_spec_for_keycode(keycode, flags) {
                if (flags & mask) != 0 {
                    self.pending_capture_mod = Some(spec);
                } else if let Some(pending) = self.pending_capture_mod.take() {
                    self.capture_next_key.store(false, Ordering::Release);
                    let _ = self.tx.try_send(HotkeyEvent::Captured(pending.into()));
                }
            } else if let Some(pending) = self.pending_capture_mod.take() {
                if (flags & FLAG_FN) == 0 && pending == "fn" {
                    self.capture_next_key.store(false, Ordering::Release);
                    let _ = self.tx.try_send(HotkeyEvent::Captured("fn".into()));
                }
            }
            return;
        }

        self.sync_external_latch();
        let cfg_guard = match self.cfg.try_read() {
            Ok(g) => g,
            Err(_) => return,
        };
        let min_dur = cfg_guard.min_duration;
        let dbl_tap = cfg_guard.double_tap;

        if let Some(idx) = self.active_mod_idx {
            if let Some(m) = cfg_guard.mods.get(idx) {
                let still_down = (flags & m.mask) != 0;
                if !still_down {
                    let is_toggle = m.is_toggle;
                    self.active_mod_idx = None;
                    drop(cfg_guard);
                    if is_toggle {
                        self.down = false;
                    } else if self.down {
                        self.on_release(min_dur, dbl_tap);
                    }
                }
                return;
            } else {
                self.active_mod_idx = None;
            }
        }

        let mut matched: Option<(usize, bool, bool, bool)> = None;
        for (idx, m) in cfg_guard.mods.iter().enumerate() {
            if m.is_caps {
                if keycode == KEY_CAPS {
                    matched = Some((idx, (flags & FLAG_CAPS) != 0, m.is_toggle, true));
                    break;
                }
                continue;
            }
            if let Some(wk) = m.want_key {
                if keycode == wk && (flags & m.mask) != 0 {
                    matched = Some((idx, true, m.is_toggle, false));
                    break;
                }
            } else if (keycode == KEY_FN || keycode == 0) && (flags & m.mask) != 0 {
                matched = Some((idx, true, m.is_toggle, false));
                break;
            }
        }
        drop(cfg_guard);

        if let Some((idx, is_down, is_toggle, is_caps)) = matched {
            if is_caps && is_toggle {
                self.on_toggle_press();
            } else if is_caps {
                if is_down && !self.down {
                    self.on_press();
                } else if !is_down && self.down {
                    self.on_release(min_dur, dbl_tap);
                }
            } else if is_toggle {
                self.active_mod_idx = Some(idx);
                self.down = true;
                self.on_toggle_press();
            } else {
                self.active_mod_idx = Some(idx);
                self.on_press();
            }
        }
    }

    /// Carbon RegisterEventHotKey press/release callback (runs on main thread, zero permissions).
    fn handle_carbon_hotkey(&mut self, pressed: bool, keycode: i64, flags: u64) {
        if self.capture_next_key.load(Ordering::Acquire) {
            return;
        }
        self.sync_external_latch();
        let cfg_guard = match self.cfg.try_read() {
            Ok(g) => g,
            Err(_) => return,
        };
        let min_dur = cfg_guard.min_duration;
        let dbl_tap = cfg_guard.double_tap;
        let is_toggle =
            cfg_guard.toggle_mode || cfg_guard.toggles.contains(&Trigger::Key(keycode, flags));
        drop(cfg_guard);

        if is_toggle {
            if pressed {
                self.on_toggle_press();
            }
        } else if pressed && !self.down {
            self.on_press();
        } else if !pressed && self.down {
            self.on_release(min_dur, dbl_tap);
        }
    }
}

extern "C" fn on_carbon_hk(pressed: i32, keycode: i32, cg_flags: u64) {
    let ptr = MAIN_STATE_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let state = unsafe { &mut *ptr };
    state.handle_carbon_hotkey(pressed != 0, keycode as i64, cg_flags);
}

extern "C" fn on_nsevent_flags(keycode: i32, cg_flags: u64) {
    let ptr = MAIN_STATE_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let state = unsafe { &mut *ptr };
    state.handle_flags_changed(keycode as i64, cg_flags);
}

extern "C" fn tap_callback(
    _proxy: CGEventTapProxy,
    etype: CGEventType,
    event: CGEventRef,
    user_info: *mut c_void,
) -> CGEventRef {
    if user_info.is_null() {
        return event;
    }
    let state = unsafe { &mut *(user_info as *mut TapState) };

    if etype == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT || etype == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
    {
        warn!("CGEventTap disabled ({etype}), re-enabling");
        if !state.tap_port.is_null() {
            unsafe { CGEventTapEnable(state.tap_port, true) };
        }
        return event;
    }

    if state.capture_next_key.load(Ordering::Acquire) {
        match etype {
            K_CG_EVENT_KEY_DOWN => {
                let repeat = unsafe {
                    CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_AUTOREPEAT)
                } != 0;
                if repeat {
                    return event;
                }
                let keycode =
                    unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
                state.pending_capture_mod = None;
                state.capture_next_key.store(false, Ordering::Release);
                if keycode == KEY_ESCAPE {
                    let _ = state.tx.try_send(HotkeyEvent::CaptureCancelled);
                    return event;
                }
                let mods = (unsafe { CGEventGetFlags(event) }) & MOD_MASK;
                let spec = if mods == 0 {
                    if let Some(fk) = fkey_name(keycode) {
                        fk.to_string()
                    } else if keycode == KEY_SPACE {
                        "space".to_string()
                    } else {
                        format!("key:{keycode}")
                    }
                } else {
                    format!("key:{keycode}+{mods}")
                };
                let _ = state.tx.try_send(HotkeyEvent::Captured(spec));
                return event;
            }
            K_CG_EVENT_FLAGS_CHANGED => {
                let flags = unsafe { CGEventGetFlags(event) };
                let keycode =
                    unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
                state.handle_flags_changed(keycode, flags);
                return event;
            }
            K_CG_EVENT_OTHER_MOUSE_DOWN => {
                let button =
                    unsafe { CGEventGetIntegerValueField(event, K_CG_MOUSE_EVENT_BUTTON_NUMBER) };
                state.pending_capture_mod = None;
                state.capture_next_key.store(false, Ordering::Release);
                let _ = state.tx.try_send(HotkeyEvent::Captured(format!("mouse:{button}")));
                return event;
            }
            _ => return event,
        }
    }

    state.sync_external_latch();

    let cfg_guard = match state.cfg.try_read() {
        Ok(g) => g,
        Err(_) => return event,
    };
    if cfg_guard.hardware_only {
        let pid = unsafe { CGEventGetIntegerValueField(event, K_CG_EVENT_SOURCE_UNIX_PROCESS_ID) };
        if pid != 0 {
            return event;
        }
    }
    let min_dur = cfg_guard.min_duration;
    let dbl_tap = cfg_guard.double_tap;

    match etype {
        K_CG_EVENT_FLAGS_CHANGED => {
            drop(cfg_guard);
            let flags = unsafe { CGEventGetFlags(event) };
            let keycode =
                unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
            state.handle_flags_changed(keycode, flags);
        }
        K_CG_EVENT_KEY_DOWN => {
            let keycode =
                unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
            if keycode == KEY_ESCAPE && (state.down || state.latched) {
                drop(cfg_guard);
                state.latched = false;
                state.down = false;
                state.active_mod_idx = None;
                state.swallow_release = true;
                info!("hotkey: escape cancel");
                let _ = state.tx.try_send(HotkeyEvent::Cancel);
            }
        }
        K_CG_EVENT_OTHER_MOUSE_DOWN | K_CG_EVENT_OTHER_MOUSE_UP => {
            let button =
                unsafe { CGEventGetIntegerValueField(event, K_CG_MOUSE_EVENT_BUTTON_NUMBER) };
            if cfg_guard.buttons.contains(&button) {
                let is_toggle =
                    cfg_guard.toggle_mode || cfg_guard.toggles.contains(&Trigger::Mouse(button));
                drop(cfg_guard);
                if is_toggle {
                    if etype == K_CG_EVENT_OTHER_MOUSE_DOWN {
                        state.on_toggle_press();
                    }
                } else if etype == K_CG_EVENT_OTHER_MOUSE_DOWN && !state.down {
                    state.on_press();
                } else if etype == K_CG_EVENT_OTHER_MOUSE_UP && state.down {
                    state.on_release(min_dur, dbl_tap);
                }
            }
        }
        _ => {}
    }

    event
}

fn sync_carbon_hotkeys(compiled: &TriggerConfigCompiled) {
    unsafe {
        ff_hotkeys_clear_carbon();
        for &(code, flags) in &compiled.keys {
            ff_hotkeys_register_carbon(code as i32, flags);
            info!(
                "Carbon RegisterEventHotKey registered: keycode={code} flags=0x{flags:x}"
            );
        }
    }
}

pub struct HotkeyHandle {
    cfg: Arc<RwLock<TriggerConfigCompiled>>,
    external_cancel_latch: Arc<AtomicBool>,
    capture_next_key: Arc<AtomicBool>,
    tap_port: CFMachPortRef,
    source: CFRunLoopSourceRef,
    state_ptr: *mut TapState,
}

unsafe impl Send for HotkeyHandle {}

impl HotkeyHandle {
    /// Always succeeds on the main RunLoop thread: installs Carbon RegisterEventHotKey +
    /// NSEvent FlagsChanged immediately (zero permissions required), and also attaches
    /// CGEventTap(Default) if AXIsProcessTrusted() is already true.
    pub fn install(cfg: &HotkeyConfig, tx: Sender<HotkeyEvent>) -> Self {
        let compiled_val = TriggerConfigCompiled::from_cfg(cfg);
        let compiled = Arc::new(RwLock::new(compiled_val.clone()));
        let external_cancel_latch = Arc::new(AtomicBool::new(false));
        let capture_next_key = Arc::new(AtomicBool::new(false));
        let boxed = Box::new(TapState {
            cfg: Arc::clone(&compiled),
            tx,
            tap_port: std::ptr::null_mut(),
            down: false,
            active_mod_idx: None,
            latched: false,
            swallow_release: false,
            down_at: None,
            last_tap_at: None,
            latched_at: None,
            external_cancel_latch: Arc::clone(&external_cancel_latch),
            capture_next_key: Arc::clone(&capture_next_key),
            pending_capture_mod: None,
        });
        let state_ptr = Box::into_raw(boxed);
        MAIN_STATE_PTR.store(state_ptr, Ordering::Release);

        // Layer 1 & 2: zero-permission Carbon hotkeys + NSEvent FlagsChanged monitor
        unsafe {
            ff_hotkeys_init(Some(on_carbon_hk), Some(on_nsevent_flags));
        }
        sync_carbon_hotkeys(&compiled_val);

        let mut handle = Self {
            cfg: compiled,
            external_cancel_latch,
            capture_next_key,
            tap_port: std::ptr::null_mut(),
            source: std::ptr::null_mut(),
            state_ptr,
        };

        // Layer 3: attach CGEventTap(Default) ONLY if Accessibility is truly granted
        handle.try_attach_cg_tap();
        info!(
            "Hotkey engine ready (mode={}, triggers={:?}, cg_tap={}, ax_trusted={})",
            cfg.mode,
            cfg.triggers,
            handle.has_cg_tap(),
            Self::check_accessibility()
        );
        handle
    }

    pub fn has_cg_tap(&self) -> bool {
        !self.tap_port.is_null()
    }

    /// Must be called on the main RunLoop thread. Attaches CGEventTap(Default) ONLY when
    /// AXIsProcessTrusted() is genuinely true (never creates a zombie ListenOnly tap).
    pub fn try_attach_cg_tap(&mut self) -> bool {
        if !self.tap_port.is_null() {
            return true;
        }
        if unsafe { ff_accessibility_trusted(0) == 0 } {
            unsafe { ff_hotkeys_set_flags_monitor_enabled(1) };
            return false;
        }

        let mask: CGEventMask = (1u64 << K_CG_EVENT_FLAGS_CHANGED)
            | (1u64 << K_CG_EVENT_KEY_DOWN)
            | (1u64 << K_CG_EVENT_KEY_UP)
            | (1u64 << K_CG_EVENT_OTHER_MOUSE_DOWN)
            | (1u64 << K_CG_EVENT_OTHER_MOUSE_UP);

        let tap_port = unsafe {
            CGEventTapCreate(
                K_CG_SESSION_EVENT_TAP,
                K_CG_HEAD_INSERT_EVENT_TAP,
                K_CG_EVENT_TAP_OPTION_DEFAULT,
                mask,
                tap_callback,
                self.state_ptr as *mut c_void,
            )
        };

        if tap_port.is_null() {
            warn!("AXIsProcessTrusted=true but CGEventTapCreate(Default) returned NULL");
            unsafe { ff_hotkeys_set_flags_monitor_enabled(1) };
            return false;
        }

        unsafe {
            (*self.state_ptr).tap_port = tap_port;
            let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap_port, 0);
            CFRunLoopAddSource(CFRunLoopGetCurrent(), source, kCFRunLoopCommonModes);
            CGEventTapEnable(tap_port, true);
            // Hand modifier events over to CGEventTap so there is zero double-firing
            ff_hotkeys_set_flags_monitor_enabled(0);
            self.tap_port = tap_port;
            self.source = source;
        }
        info!("CGEventTap(Default) attached on main RunLoop");
        true
    }

    pub fn update_config(&self, cfg: &HotkeyConfig) {
        let compiled_val = TriggerConfigCompiled::from_cfg(cfg);
        if let Ok(mut w) = self.cfg.write() {
            *w = compiled_val.clone();
            self.external_cancel_latch.store(true, Ordering::Release);
            sync_carbon_hotkeys(&compiled_val);
            info!(
                "hotkey config live-reloaded (mode={}, triggers={:?})",
                cfg.mode, cfg.triggers
            );
        }
    }

    pub fn cancel_latch(&self) {
        self.external_cancel_latch.store(true, Ordering::Release);
    }

    pub fn start_key_capture(&self) {
        self.external_cancel_latch.store(true, Ordering::Release);
        self.capture_next_key.store(true, Ordering::Release);
    }

    #[allow(dead_code)]
    pub fn cancel_key_capture(&self) {
        self.capture_next_key.store(false, Ordering::Release);
    }

    pub fn check_accessibility() -> bool {
        unsafe { ff_accessibility_trusted(0) != 0 }
    }
}

impl Drop for HotkeyHandle {
    fn drop(&mut self) {
        MAIN_STATE_PTR.store(std::ptr::null_mut(), Ordering::Release);
        unsafe {
            ff_hotkeys_set_flags_monitor_enabled(0);
            ff_hotkeys_clear_carbon();
            if !self.tap_port.is_null() {
                CGEventTapEnable(self.tap_port, false);
            }
            if !self.source.is_null() {
                CFRunLoopRemoveSource(CFRunLoopGetCurrent(), self.source, kCFRunLoopCommonModes);
                CFRelease(self.source);
            }
            if !self.tap_port.is_null() {
                CFRelease(self.tap_port);
            }
            if !self.state_ptr.is_null() {
                drop(Box::from_raw(self.state_ptr));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_all_triggers_and_labels() {
        assert_eq!(parse_trigger("fn"), Some(Trigger::ModFn));
        assert_eq!(parse_trigger("ralt"), Some(Trigger::ModRAlt));
        assert_eq!(parse_trigger("lalt"), Some(Trigger::ModLAlt));
        assert_eq!(parse_trigger("rcmd"), Some(Trigger::ModRCmd));
        assert_eq!(parse_trigger("lcmd"), Some(Trigger::ModLCmd));
        assert_eq!(parse_trigger("rctrl"), Some(Trigger::ModRCtrl));
        assert_eq!(parse_trigger("lctrl"), Some(Trigger::ModLCtrl));
        assert_eq!(parse_trigger("rshift"), Some(Trigger::ModRShift));
        assert_eq!(parse_trigger("lshift"), Some(Trigger::ModLShift));
        assert_eq!(parse_trigger("caps"), Some(Trigger::ModCaps));
        assert_eq!(parse_trigger("f18"), Some(Trigger::Key(79, 0)));
        assert_eq!(parse_trigger("space"), Some(Trigger::Key(KEY_SPACE, 0)));
        assert_eq!(parse_trigger("opt+space"), Some(Trigger::Key(KEY_SPACE, FLAG_ALT)));
        assert_eq!(parse_trigger("mouse:3"), Some(Trigger::Mouse(3)));
        assert_eq!(
            parse_trigger(&format!("key:{KEY_SPACE}+{FLAG_ALT}")),
            Some(Trigger::Key(KEY_SPACE, FLAG_ALT))
        );

        assert_eq!(format_trigger_label("ralt"), "Right Option");
        assert_eq!(format_trigger_label("opt+space"), "Option + Space");
        assert_eq!(format_trigger_label("f18"), "F18");
    }

    #[test]
    fn test_toggle_mode_compiles_modifiers_as_toggle() {
        let cfg = HotkeyConfig {
            mode: "toggle".into(),
            triggers: vec!["ralt".into(), "f18".into()],
            ..HotkeyConfig::default()
        };
        let compiled = TriggerConfigCompiled::from_cfg(&cfg);
        assert!(compiled.toggle_mode);
        assert_eq!(compiled.mods.len(), 1);
        assert!(compiled.mods[0].is_toggle);
        assert!(compiled.toggles.contains(&Trigger::Key(79, 0)));
    }
}
