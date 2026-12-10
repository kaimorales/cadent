//! Instant text delivery at the user's cursor or selection.
//!
//! - Fast path (~0.5–1.5 ms): direct AXSelectedText write on the already-probed AXUIElementRef
//!   (replaces highlighted selection or inserts at caret; zero clipboard touch).
//! - Universal instant paste (~0.5–1.5 ms): uses a clipboard snapshot pre-captured in the
//!   background *while the user was speaking*, writes text via synchronous NSPasteboard IPC,
//!   immediately posts a clean private-state Cmd+V (zero artificial sleep, immune to releasing
//!   modifier keys), and restores the previous clipboard asynchronously 300 ms later.
//! - No text box focused (~0.3 ms): writes straight to the clipboard without restoring.

use crate::config::OutputConfig;
use crate::context::FocusedTarget;
use crate::ffi::{
    FFClipboardSnapshot, ff_clipboard_change_count, ff_clipboard_free, ff_clipboard_restore,
    ff_clipboard_snapshot, ff_clipboard_write_text, to_cstring,
};
use crossbeam_channel::Receiver;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

type CGEventSourceRef = *mut c_void;
type CGEventRef = *mut c_void;

/// kCGEventSourceStatePrivate (-1): guarantees synthetic Cmd+V is never corrupted by
/// physically held/releasing hotkey modifiers (e.g. Right Option, Control, Shift).
const K_CG_EVENT_SOURCE_STATE_PRIVATE: i32 = -1;
const K_CG_HID_EVENT_TAP: u32 = 0;
const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 0x0010_0000;
const KEY_V: u16 = 9;

unsafe extern "C" {
    fn CGEventSourceCreate(state_id: i32) -> CGEventSourceRef;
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
    AutoClipboard,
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
    fn into_raw(mut self) -> *mut FFClipboardSnapshot {
        let ptr = self.0;
        self.0 = std::ptr::null_mut();
        ptr
    }
}

impl Drop for SendSnap {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ff_clipboard_free(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

/// Clipboard snapshot taken off the critical path while the user is speaking.
pub struct PreSnapshot {
    snap: SendSnap,
    change_count: i64,
}

/// Spawn a lightweight background clipboard snapshot at recording start so key-up pays 0.0 ms.
pub fn spawn_presnapshot() -> Receiver<PreSnapshot> {
    let (tx, rx) = crossbeam_channel::bounded(1);
    std::thread::Builder::new()
        .name("cadent-clip-snap".into())
        .spawn(move || {
            let cc = unsafe { ff_clipboard_change_count() };
            let ptr = unsafe { ff_clipboard_snapshot() };
            if !ptr.is_null() {
                let _ = tx.send(PreSnapshot {
                    snap: SendSnap(ptr),
                    change_count: cc,
                });
            }
        })
        .ok();
    rx
}

struct CachedSource(CGEventSourceRef);
unsafe impl Send for CachedSource {}
unsafe impl Sync for CachedSource {}

static PRIVATE_EVENT_SOURCE: OnceLock<CachedSource> = OnceLock::new();

fn cached_event_source() -> CGEventSourceRef {
    PRIVATE_EVENT_SOURCE
        .get_or_init(|| CachedSource(unsafe { CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_PRIVATE) }))
        .0
}

pub fn warmup_event_source() {
    let _ = cached_event_source();
}

fn post_cmd_v() {
    unsafe {
        let src = cached_event_source();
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
    }
}

/// Fit `text` to the characters immediately before and after the caret or selected range.
pub fn compose_boundary(
    text: &str,
    before: Option<&str>,
    after_char: Option<char>,
    preserve_case: bool,
    trailing_space: bool,
    known: &[String],
) -> String {
    if text.is_empty() {
        return String::new();
    }

    const NO_SPACE_AFTER: &str = " \t\n\r([{\"'“‘/";
    const NO_SPACE_BEFORE: &str = ",.;:!?)]}%'’”";
    const NO_TRAILING_BEFORE: &str = " \t\n\r,.;:!?)]}'’”";
    const SENTENCE_END: &str = ".!?\n\r";

    let add_trailing = trailing_space
        && !text.ends_with('\n')
        && !after_char.map(|c| NO_TRAILING_BEFORE.contains(c)).unwrap_or(false);

    let Some(before) = before else {
        return if add_trailing {
            format!("{text} ")
        } else {
            text.to_string()
        };
    };

    let first_ch = text.chars().next().unwrap_or(' ');
    let lead = match before.chars().last() {
        Some(prev) if !NO_SPACE_AFTER.contains(prev) && !NO_SPACE_BEFORE.contains(first_ch) => " ",
        _ => "",
    };

    let mut adjusted = text.to_string();
    let tail = before.trim_end_matches([' ', '\t']);
    if !preserve_case {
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
    }

    if add_trailing {
        format!("{lead}{adjusted} ")
    } else {
        format!("{lead}{adjusted}")
    }
}

/// Instant text delivery using the single-IPC `FocusedTarget` and optional pre-captured snapshot.
pub fn deliver_fast(
    target: &FocusedTarget,
    text: &str,
    cfg: &OutputConfig,
    known: &[String],
    pre_snap: Option<PreSnapshot>,
) -> DeliveryReport {
    let t0 = Instant::now();

    if target.no_text_target {
        copy_to_clipboard(text);
        return DeliveryReport {
            inserted: text.to_string(),
            method: DeliveryMethod::AutoClipboard,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let composed = compose_boundary(
        text,
        target.before.as_deref(),
        target.after_char,
        target.selected_starts_upper,
        cfg.trailing_space,
        known,
    );
    if composed.is_empty() {
        return DeliveryReport {
            inserted: String::new(),
            method: DeliveryMethod::AxDirect,
            elapsed_ms: 0.0,
        };
    }

    // 1. Direct AXSelectedText replacement (~0.5–1.5 ms, never touches clipboard)
    if cfg.prefer_ax_insert && target.try_ax_insert(&composed) {
        return DeliveryReport {
            inserted: composed,
            method: DeliveryMethod::AxDirect,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    // 2. Instant universal Cmd+V paste (~0.5–1.5 ms, zero artificial sleep)
    let snap = if cfg.restore_clipboard {
        let cur_cc = unsafe { ff_clipboard_change_count() };
        match pre_snap {
            Some(ps) if ps.change_count == cur_cc => Some(ps.snap),
            _ => Some(SendSnap(unsafe { ff_clipboard_snapshot() })),
        }
    } else {
        None
    };

    // Synchronous XPC write to pboard — committed before ff_clipboard_write_text returns
    let cstr = to_cstring(&composed);
    let change_count = unsafe { ff_clipboard_write_text(cstr.as_ptr()) };
    post_cmd_v();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(snap) = snap {
        std::thread::Builder::new()
            .name("cadent-clip-restore".into())
            .spawn(move || {
                // Allow target apps (including Electron) plenty of time to consume Cmd+V
                std::thread::sleep(Duration::from_millis(300));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_selection_replacement_avoids_double_space_and_preserves_case() {
        // Replacing selected "Tuesday" inside "Meet on Tuesday at 3."
        let out = compose_boundary("Thursday", Some("Meet on "), Some(' '), true, true, &[]);
        assert_eq!(out, "Thursday");

        // Replacing selected "hello" before punctuation "."
        let out2 = compose_boundary("World", Some("Say "), Some('.'), false, true, &[]);
        assert_eq!(out2, "world");

        // Normal append at end of field (after_char = None) keeps trailing space
        let out3 = compose_boundary("Hello world.", Some(""), None, false, true, &[]);
        assert_eq!(out3, "Hello world. ");

        // Mid-sentence insertion without preceding space adds leading space
        let out4 = compose_boundary("And more", Some("Done"), None, false, true, &[]);
        assert_eq!(out4, " and more ");
    }
}
