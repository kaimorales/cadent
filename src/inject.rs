//! Ultra-fast text delivery at the user's cursor.
//!
//! Fast path (~1–3 ms): direct AXSelectedText write on native macOS controls (zero clipboard touch!).
//! Universal fallback (~10–15 ms): full multi-type NSPasteboard snapshot + CGEventPost(Cmd+V) +
//! asynchronous restore that preserves images, RTF, files, and checks changeCount before restoring.

use crate::config::OutputConfig;
use crate::context;
use crate::ffi::{
    FFClipboardSnapshot, ff_clipboard_restore, ff_clipboard_snapshot, ff_clipboard_write_text,
    to_cstring,
};
use std::ffi::c_void;
use std::time::{Duration, Instant};

type CGEventSourceRef = *mut c_void;
type CGEventRef = *mut c_void;

const K_CG_EVENT_SOURCE_STATE_HID_SYSTEM_STATE: u32 = 1;
const K_CG_HID_EVENT_TAP: u32 = 0;
const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 0x0010_0000;
const KEY_V: u16 = 9;

unsafe extern "C" {
    fn CGEventSourceCreate(state_id: u32) -> CGEventSourceRef;
    fn CGEventCreateKeyboardEvent(
        source: CGEventSourceRef,
        virtual_key: u16,
        key_down: bool,
    ) -> CGEventRef;
    fn CGEventSetFlags(event: CGEventRef, flags: u64);
    fn CGEventPost(tap: u32, event: CGEventRef);
    fn CFRelease(cf: *const c_void);
}

#[derive(Debug, Clone, Copy)]
pub enum DeliveryMethod {
    AxDirect,
    ClipboardPaste,
}

#[derive(Debug, Clone)]
pub struct DeliveryReport {
    pub inserted: String,
    pub method: DeliveryMethod,
    pub elapsed_ms: f64,
}

struct SendSnap(*mut FFClipboardSnapshot);
unsafe impl Send for SendSnap {}
impl SendSnap {
    fn into_raw(self) -> *mut FFClipboardSnapshot {
        self.0
    }
}

fn post_cmd_v() {
    unsafe {
        let src = CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_HID_SYSTEM_STATE);
        let down = CGEventCreateKeyboardEvent(src, KEY_V, true);
        let up = CGEventCreateKeyboardEvent(src, KEY_V, false);
        CGEventSetFlags(down, K_CG_EVENT_FLAG_MASK_COMMAND);
        CGEventSetFlags(up, K_CG_EVENT_FLAG_MASK_COMMAND);
        CGEventPost(K_CG_HID_EVENT_TAP, down);
        CGEventPost(K_CG_HID_EVENT_TAP, up);
        if !down.is_null() {
            CFRelease(down);
        }
        if !up.is_null() {
            CFRelease(up);
        }
        if !src.is_null() {
            CFRelease(src);
        }
    }
}

/// Fit `text` to the characters immediately preceding the caret.
pub fn compose_boundary(
    text: &str,
    before: Option<&str>,
    trailing_space: bool,
    known: &[String],
) -> String {
    if text.is_empty() {
        return String::new();
    }
    let Some(before) = before else {
        return if trailing_space && !text.ends_with('\n') {
            format!("{text} ")
        } else {
            text.to_string()
        };
    };

    const NO_SPACE_AFTER: &str = " \t\n\r([{\"'“‘/";
    const NO_SPACE_BEFORE: &str = ",.;:!?)]}%'’”";
    const SENTENCE_END: &str = ".!?\n\r";

    let first_ch = text.chars().next().unwrap_or(' ');
    let lead = match before.chars().last() {
        Some(prev) if !NO_SPACE_AFTER.contains(prev) && !NO_SPACE_BEFORE.contains(first_ch) => " ",
        _ => "",
    };

    let mut adjusted = text.to_string();
    let tail = before.trim_end_matches([' ', '\t']);
    if let Some(last) = tail.chars().last() {
        if !SENTENCE_END.contains(last) && !NO_SPACE_BEFORE.contains(first_ch) {
            let first_word = text
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(|c: char| ".,;:!?\"'".contains(c));
            let keep_cap = first_word == "I"
                || first_word.starts_with("I'")
                || (first_word.len() > 1 && first_word.chars().all(|c| !c.is_lowercase()))
                || known.iter().any(|k| {
                    let kl = k.to_lowercase();
                    let fl = first_word.to_lowercase();
                    kl == fl || kl.starts_with(&(fl + " "))
                });
            if !keep_cap && first_ch.is_uppercase() {
                let mut chars = text.chars();
                if let Some(c) = chars.next() {
                    adjusted = format!("{}{}", c.to_lowercase(), chars.as_str());
                }
            }
        }
    }

    if adjusted.ends_with('\n') || !trailing_space {
        format!("{lead}{adjusted}")
    } else {
        format!("{lead}{adjusted} ")
    }
}

pub fn deliver(
    text: &str,
    cfg: &OutputConfig,
    before: Option<&str>,
    known: &[String],
) -> DeliveryReport {
    let t0 = Instant::now();
    let composed = compose_boundary(text, before, cfg.trailing_space, known);
    if composed.is_empty() {
        return DeliveryReport {
            inserted: String::new(),
            method: DeliveryMethod::AxDirect,
            elapsed_ms: 0.0,
        };
    }

    // 1. Ultra-fast AX direct insert (~1–3 ms, never touches clipboard!)
    if cfg.prefer_ax_insert && context::try_ax_insert_at_caret(&composed) {
        return DeliveryReport {
            inserted: composed,
            method: DeliveryMethod::AxDirect,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    // 2. Universal multi-type clipboard paste (~10–15 ms)
    let snap = if cfg.restore_clipboard {
        Some(SendSnap(unsafe { ff_clipboard_snapshot() }))
    } else {
        None
    };

    let cstr = to_cstring(&composed);
    let change_count = unsafe { ff_clipboard_write_text(cstr.as_ptr()) };
    // Minimal 12ms settle for WindowServer/pasteboard synchronization before Cmd+V
    std::thread::sleep(Duration::from_millis(12));
    post_cmd_v();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(snap) = snap {
        std::thread::Builder::new()
            .name("ff-clip-restore".into())
            .spawn(move || {
                // Wait long enough for slow Electron apps to finish reading the pasteboard
                std::thread::sleep(Duration::from_millis(350));
                let ptr = snap.into_raw();
                unsafe { ff_clipboard_restore(ptr, change_count) };
            })
            .ok();
    }

    DeliveryReport {
        inserted: composed,
        method: DeliveryMethod::ClipboardPaste,
        elapsed_ms,
    }
}

pub fn copy_to_clipboard(text: &str) {
    let cstr = to_cstring(text);
    unsafe { ff_clipboard_write_text(cstr.as_ptr()) };
}
