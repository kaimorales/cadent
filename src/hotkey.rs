//! Pure C CoreGraphics CGEventTap hotkey listener.
//!
//! Runs on the main NSRunLoop thread and NEVER blocks, NEVER locks a heavy mutex,
//! and NEVER touches CoreAudio or I/O. Every callback completes in microseconds and
//! dispatches events over a lock-free channel to the single-owner engine actor.

use crate::config::HotkeyConfig;
use crossbeam_channel::Sender;
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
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
const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 1;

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

const FLAG_FN: u64 = 0x0080_0000;
const FLAG_ALT: u64 = 0x0008_0000;
const FLAG_CMD: u64 = 0x0010_0000;
const MOD_MASK: u64 = 0x001F_0000;

const KEY_RIGHT_ALT: i64 = 61;
const KEY_RIGHT_CMD: i64 = 54;
const KEY_ESCAPE: i64 = 53;
const LATCH_GRACE: Duration = Duration::from_millis(550);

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
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Trigger {
    ModFn,
    ModRAlt,
    ModRCmd,
    Mouse(i64),
    Key(i64, u64),
}

pub fn parse_trigger(spec: &str) -> Option<Trigger> {
    let s = spec.trim().to_lowercase();
    match s.as_str() {
        "fn" | "fn_hold" => Some(Trigger::ModFn),
        "ralt" | "ralt_hold" => Some(Trigger::ModRAlt),
        "rcmd" | "rcmd_hold" => Some(Trigger::ModRCmd),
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

#[derive(Debug, Clone)]
struct TriggerConfigCompiled {
    mods: Vec<(u64, Option<i64>)>,
    buttons: HashSet<i64>,
    keys: Vec<(i64, u64)>,
    toggles: HashSet<Trigger>,
    min_duration: Duration,
    double_tap: Duration,
    hardware_only: bool,
}

impl TriggerConfigCompiled {
    fn from_cfg(cfg: &HotkeyConfig) -> Self {
        let mut mods = Vec::new();
        let mut buttons = HashSet::new();
        let mut keys = Vec::new();
        for t in &cfg.triggers {
            match parse_trigger(t) {
                Some(Trigger::ModFn) => mods.push((FLAG_FN, None)),
                Some(Trigger::ModRAlt) => mods.push((FLAG_ALT, Some(KEY_RIGHT_ALT))),
                Some(Trigger::ModRCmd) => mods.push((FLAG_CMD, Some(KEY_RIGHT_CMD))),
                Some(Trigger::Mouse(b)) => {
                    buttons.insert(b);
                }
                Some(Trigger::Key(c, f)) => keys.push((c, f)),
                None => warn!("ignoring unknown trigger: {t}"),
            }
        }
        let toggles = cfg
            .toggle_triggers
            .iter()
            .filter_map(|s| parse_trigger(s))
            .collect();
        Self {
            mods,
            buttons,
            keys,
            toggles,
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
    latched: bool,
    swallow_release: bool,
    down_at: Option<Instant>,
    last_tap_at: Option<Instant>,
    latched_at: Option<Instant>,
    external_cancel_latch: Arc<AtomicBool>,
}

impl TapState {
    fn sync_external_latch(&mut self) {
        if self.external_cancel_latch.swap(false, Ordering::AcqRel) {
            self.latched = false;
            self.down = false;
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
            let _ = self.tx.try_send(HotkeyEvent::LatchStop);
            return;
        }
        self.down = false;
        self.latched = true;
        self.latched_at = Some(Instant::now());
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
            let _ = self.tx.try_send(HotkeyEvent::LatchStop);
            return;
        }
        self.down = true;
        self.down_at = Some(Instant::now());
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
                    let _ = self.tx.try_send(HotkeyEvent::Latch);
                    return;
                }
            }
            self.last_tap_at = Some(now);
            let _ = self.tx.try_send(HotkeyEvent::DiscardShort);
            return;
        }
        self.last_tap_at = None;
        let _ = self.tx.try_send(HotkeyEvent::Release {
            held_ms: held.as_millis() as u64,
        });
    }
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

    state.sync_external_latch();

    // Try non-blocking read of trigger config (allows hot reload with zero main-thread stalls).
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
            let flags = unsafe { CGEventGetFlags(event) };
            let keycode =
                unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
            let mut matched: Option<bool> = None;
            for &(mask, want_key) in &cfg_guard.mods {
                if let Some(wk) = want_key {
                    if keycode != wk {
                        continue;
                    }
                } else if (flags & mask) == 0 && !state.down {
                    continue;
                }
                matched = Some((flags & mask) != 0);
                break;
            }
            drop(cfg_guard);
            if let Some(is_down) = matched {
                if is_down && !state.down {
                    state.on_press();
                } else if !is_down && state.down {
                    state.on_release(min_dur, dbl_tap);
                }
            }
        }
        K_CG_EVENT_KEY_DOWN | K_CG_EVENT_KEY_UP => {
            let keycode =
                unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
            if etype == K_CG_EVENT_KEY_DOWN && keycode == KEY_ESCAPE && (state.down || state.latched)
            {
                drop(cfg_guard);
                state.latched = false;
                state.down = false;
                state.swallow_release = true;
                let _ = state.tx.try_send(HotkeyEvent::Cancel);
                return event;
            }

            let flags = unsafe { CGEventGetFlags(event) };
            let matched = cfg_guard
                .keys
                .iter()
                .find(|&&(c, f)| c == keycode && (f == 0 || (flags & MOD_MASK) == (f & MOD_MASK)))
                .copied();
            if let Some((c, f)) = matched {
                let is_toggle = cfg_guard.toggles.contains(&Trigger::Key(c, f));
                drop(cfg_guard);
                let repeat =
                    unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_AUTOREPEAT) }
                        != 0;
                if is_toggle {
                    if etype == K_CG_EVENT_KEY_DOWN && !repeat {
                        state.on_toggle_press();
                    }
                } else if etype == K_CG_EVENT_KEY_DOWN && !state.down && !repeat {
                    state.on_press();
                } else if etype == K_CG_EVENT_KEY_UP && state.down {
                    state.on_release(min_dur, dbl_tap);
                }
            }
        }
        K_CG_EVENT_OTHER_MOUSE_DOWN | K_CG_EVENT_OTHER_MOUSE_UP => {
            let button =
                unsafe { CGEventGetIntegerValueField(event, K_CG_MOUSE_EVENT_BUTTON_NUMBER) };
            if cfg_guard.buttons.contains(&button) {
                let is_toggle = cfg_guard.toggles.contains(&Trigger::Mouse(button));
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

pub struct HotkeyHandle {
    cfg: Arc<RwLock<TriggerConfigCompiled>>,
    external_cancel_latch: Arc<AtomicBool>,
    tap_port: CFMachPortRef,
    source: CFRunLoopSourceRef,
    state_ptr: *mut TapState,
}

unsafe impl Send for HotkeyHandle {}

impl HotkeyHandle {
    /// Must be called on the main RunLoop thread.
    pub fn install(cfg: &HotkeyConfig, tx: Sender<HotkeyEvent>) -> Option<Self> {
        let compiled = Arc::new(RwLock::new(TriggerConfigCompiled::from_cfg(cfg)));
        let external_cancel_latch = Arc::new(AtomicBool::new(false));
        let boxed = Box::new(TapState {
            cfg: Arc::clone(&compiled),
            tx,
            tap_port: std::ptr::null_mut(),
            down: false,
            latched: false,
            swallow_release: false,
            down_at: None,
            last_tap_at: None,
            latched_at: None,
            external_cancel_latch: Arc::clone(&external_cancel_latch),
        });
        let state_ptr = Box::into_raw(boxed);

        let mask: CGEventMask = (1u64 << K_CG_EVENT_FLAGS_CHANGED)
            | (1u64 << K_CG_EVENT_KEY_DOWN)
            | (1u64 << K_CG_EVENT_KEY_UP)
            | (1u64 << K_CG_EVENT_OTHER_MOUSE_DOWN)
            | (1u64 << K_CG_EVENT_OTHER_MOUSE_UP);

        let tap_port = unsafe {
            CGEventTapCreate(
                K_CG_SESSION_EVENT_TAP,
                K_CG_HEAD_INSERT_EVENT_TAP,
                K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                mask,
                tap_callback,
                state_ptr as *mut c_void,
            )
        };

        if tap_port.is_null() {
            unsafe { drop(Box::from_raw(state_ptr)) };
            return None;
        }

        unsafe {
            (*state_ptr).tap_port = tap_port;
            let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap_port, 0);
            CFRunLoopAddSource(CFRunLoopGetCurrent(), source, kCFRunLoopCommonModes);
            CGEventTapEnable(tap_port, true);
            info!("CGEventTap installed (triggers={:?})", cfg.triggers);
            Some(Self {
                cfg: compiled,
                external_cancel_latch,
                tap_port,
                source,
                state_ptr,
            })
        }
    }

    pub fn update_config(&self, cfg: &HotkeyConfig) {
        if let Ok(mut w) = self.cfg.write() {
            *w = TriggerConfigCompiled::from_cfg(cfg);
            info!("hotkey triggers live-reloaded: {:?}", cfg.triggers);
        }
    }

    pub fn cancel_latch(&self) {
        self.external_cancel_latch.store(true, Ordering::Release);
    }

    pub fn check_accessibility() -> bool {
        extern "C" fn noop(
            _: CGEventTapProxy,
            _: CGEventType,
            ev: CGEventRef,
            _: *mut c_void,
        ) -> CGEventRef {
            ev
        }
        unsafe {
            let tap = CGEventTapCreate(
                K_CG_SESSION_EVENT_TAP,
                K_CG_HEAD_INSERT_EVENT_TAP,
                K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                1u64 << K_CG_EVENT_FLAGS_CHANGED,
                noop,
                std::ptr::null_mut(),
            );
            if tap.is_null() {
                false
            } else {
                CFRelease(tap);
                true
            }
        }
    }
}

impl Drop for HotkeyHandle {
    fn drop(&mut self) {
        unsafe {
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
