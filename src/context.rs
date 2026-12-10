//! Fast, time-boxed macOS Accessibility (AXUIElement) screen context & caret reader.
//!
//! Pure C FFI against ApplicationServices + CoreFoundation (zero Python/PyObjC overhead,
//! zero autorelease pool leaks!).

use crate::config::ContextConfig;
use crate::ffi::{frontmost_app_name, frontmost_app_pid};
use regex::Regex;
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{LazyLock, mpsc};
use std::time::{Duration, Instant};

type AXUIElementRef = *mut c_void;
type CFTypeRef = *const c_void;
type CFStringRef = *const c_void;
type AXError = i32;

const K_AX_ERROR_SUCCESS: AXError = 0;
const K_AX_ERROR_NO_VALUE: AXError = -25212;
const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const K_AX_VALUE_CF_RANGE_TYPE: u32 = 4;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct CFRange {
    pub location: isize,
    pub length: isize,
}

unsafe extern "C" {
    fn AXUIElementCreateApplication(pid: i32) -> AXUIElementRef;
    fn AXUIElementCopyAttributeValue(
        element: AXUIElementRef,
        attribute: CFStringRef,
        value: *mut CFTypeRef,
    ) -> AXError;
    fn AXUIElementIsAttributeSettable(
        element: AXUIElementRef,
        attribute: CFStringRef,
        settable: *mut bool,
    ) -> AXError;
    fn AXUIElementSetAttributeValue(
        element: AXUIElementRef,
        attribute: CFStringRef,
        value: CFTypeRef,
    ) -> AXError;
    fn AXValueGetValue(value: CFTypeRef, the_type: u32, value_ptr: *mut c_void) -> bool;

    fn CFStringCreateWithBytes(
        alloc: *const c_void,
        bytes: *const u8,
        num_bytes: isize,
        encoding: u32,
        is_external: bool,
    ) -> CFStringRef;
    fn CFStringGetLength(the_string: CFStringRef) -> isize;
    fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
    fn CFStringGetCString(
        the_string: CFStringRef,
        buffer: *mut u8,
        buffer_size: isize,
        encoding: u32,
    ) -> bool;
    fn CFGetTypeID(cf: CFTypeRef) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFBooleanGetTypeID() -> usize;
    fn CFBooleanGetValue(b: CFTypeRef) -> bool;
    fn CFRelease(cf: CFTypeRef);
}

struct CfOwned(CFTypeRef);
impl Drop for CfOwned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0) };
        }
    }
}

fn cf_str(s: &str) -> CfOwned {
    let ptr = unsafe {
        CFStringCreateWithBytes(
            std::ptr::null(),
            s.as_ptr(),
            s.len() as isize,
            K_CF_STRING_ENCODING_UTF8,
            false,
        )
    };
    CfOwned(ptr)
}

unsafe fn cf_to_string(ptr: CFTypeRef) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    if unsafe { CFGetTypeID(ptr) != CFStringGetTypeID() } {
        return None;
    }
    let len = unsafe { CFStringGetLength(ptr) };
    let cap = unsafe { CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) } + 1;
    if cap <= 0 || cap > 4 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; cap as usize];
    let ok = unsafe { CFStringGetCString(ptr, buf.as_mut_ptr(), cap, K_CF_STRING_ENCODING_UTF8) };
    if !ok {
        return None;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..end]).into_owned())
}

unsafe fn ax_copy_attr(elem: AXUIElementRef, attr: &str) -> Result<CfOwned, AXError> {
    let key = cf_str(attr);
    let mut out: CFTypeRef = std::ptr::null();
    let err = unsafe { AXUIElementCopyAttributeValue(elem, key.0, &mut out) };
    if err == K_AX_ERROR_SUCCESS && !out.is_null() {
        Ok(CfOwned(out))
    } else {
        Err(err)
    }
}

unsafe fn ax_attr_string(elem: AXUIElementRef, attr: &str) -> Option<String> {
    let val = unsafe { ax_copy_attr(elem, attr) }.ok()?;
    unsafe { cf_to_string(val.0) }
}

unsafe fn ax_attr_bool(elem: AXUIElementRef, attr: &str) -> Option<bool> {
    let val = unsafe { ax_copy_attr(elem, attr) }.ok()?;
    if unsafe { CFGetTypeID(val.0) == CFBooleanGetTypeID() } {
        Some(unsafe { CFBooleanGetValue(val.0) })
    } else {
        None
    }
}

unsafe fn ax_attr_range(elem: AXUIElementRef, attr: &str) -> Option<CFRange> {
    let val = unsafe { ax_copy_attr(elem, attr) }.ok()?;
    let mut rng = CFRange::default();
    let ok = unsafe {
        AXValueGetValue(
            val.0,
            K_AX_VALUE_CF_RANGE_TYPE,
            &mut rng as *mut CFRange as *mut c_void,
        )
    };
    if ok { Some(rng) } else { None }
}

const EDITABLE_ROLES: &[&str] = &[
    "AXTextArea",
    "AXTextField",
    "AXComboBox",
    "AXWebArea",
    "AXSearchField",
];

const NON_TEXT_ROLES: &[&str] = &[
    "AXList",
    "AXOutline",
    "AXTable",
    "AXBrowser",
    "AXImage",
    "AXButton",
    "AXRow",
    "AXCell",
    "AXMenuBar",
    "AXMenuItem",
    "AXCheckBox",
    "AXRadioButton",
    "AXPopUpButton",
];

/// Fast direct text insertion at the caret via AXSelectedText (~1–3ms, zero clipboard touch!).
/// Verifies that the element is editable & settable before writing.
pub fn try_ax_insert_at_caret(text: &str) -> bool {
    let pid = frontmost_app_pid();
    if pid <= 0 {
        return false;
    }
    unsafe {
        let app_el = CfOwned(AXUIElementCreateApplication(pid));
        if app_el.0.is_null() {
            return false;
        }
        let focused = match ax_copy_attr(app_el.0 as AXUIElementRef, "AXFocusedUIElement") {
            Ok(v) => v,
            Err(_) => return false,
        };
        let el = focused.0 as AXUIElementRef;
        let role = ax_attr_string(el, "AXRole").unwrap_or_default();
        // Only direct-insert into native standard text controls (Electron/WebArea often accept
        // AXSelectedText silently without updating internal React/ProseMirror state).
        if role != "AXTextArea" && role != "AXTextField" && role != "AXSearchField" {
            return false;
        }
        let attr = cf_str("AXSelectedText");
        let mut settable = false;
        if AXUIElementIsAttributeSettable(el, attr.0, &mut settable) != K_AX_ERROR_SUCCESS
            || !settable
        {
            return false;
        }
        let before_range = ax_attr_range(el, "AXSelectedTextRange");
        let val = cf_str(text);
        if AXUIElementSetAttributeValue(el, attr.0, val.0) != K_AX_ERROR_SUCCESS {
            return false;
        }
        // Verify the caret actually moved (catches apps that return 0 but ignore AX writes)
        if let (Some(b), Some(a)) = (before_range, ax_attr_range(el, "AXSelectedTextRange")) {
            let expected_delta = text.encode_utf16().count() as isize;
            if a.location == b.location && expected_delta > 0 {
                return false;
            }
        }
        true
    }
}

/// True only when Accessibility confirms there is certainly no text box focused.
pub fn no_text_target() -> bool {
    let pid = frontmost_app_pid();
    if pid <= 0 {
        return false;
    }
    unsafe {
        let app_el = CfOwned(AXUIElementCreateApplication(pid));
        if app_el.0.is_null() {
            return false;
        }
        match ax_copy_attr(app_el.0 as AXUIElementRef, "AXFocusedUIElement") {
            Err(K_AX_ERROR_NO_VALUE) => true,
            Err(_) => false,
            Ok(focused) => {
                let el = focused.0 as AXUIElementRef;
                let role = match ax_attr_string(el, "AXRole") {
                    Some(r) => r,
                    None => return false,
                };
                let editable = ax_attr_bool(el, "AXEditable").unwrap_or(false);
                NON_TEXT_ROLES.contains(&role.as_str()) && !editable
            }
        }
    }
}

/// Read up to `chars` of text immediately before the caret in the focused editable field.
pub fn caret_context(chars: usize) -> Option<String> {
    let pid = frontmost_app_pid();
    if pid <= 0 {
        return None;
    }
    unsafe {
        let app_el = CfOwned(AXUIElementCreateApplication(pid));
        if app_el.0.is_null() {
            return None;
        }
        let focused = ax_copy_attr(app_el.0 as AXUIElementRef, "AXFocusedUIElement").ok()?;
        let el = focused.0 as AXUIElementRef;
        let role = ax_attr_string(el, "AXRole")?;
        if !EDITABLE_ROLES.contains(&role.as_str()) {
            return None;
        }
        let rng = ax_attr_range(el, "AXSelectedTextRange")?;
        let val = ax_attr_string(el, "AXValue")?;
        // AXSelectedTextRange is UTF-16 code unit offset; convert carefully.
        let utf16_loc = rng.location.max(0) as usize;
        let mut byte_idx = 0usize;
        let mut seen_u16 = 0usize;
        for ch in val.chars() {
            if seen_u16 >= utf16_loc {
                break;
            }
            seen_u16 += ch.len_utf16();
            byte_idx += ch.len_utf8();
        }
        let prefix = &val[..byte_idx];
        let start = prefix
            .char_indices()
            .rev()
            .nth(chars.saturating_sub(1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        Some(prefix[start..].to_string())
    }
}

#[derive(Debug, Clone, Default)]
pub struct ScreenContext {
    pub app: String,
    pub hints: Vec<String>,
    pub elapsed_ms: f64,
}

pub fn is_app_denied(app: &str, cfg: &ContextConfig) -> bool {
    let low = app.trim().to_lowercase();
    cfg.apps_denied
        .iter()
        .any(|d| d.trim().to_lowercase() == low)
}

/// Time-boxed screen context reader (runs AX query on a worker thread, gives up at `timeout_ms`).
pub fn gather_context(cfg: &ContextConfig, known_terms: &[String]) -> ScreenContext {
    let t0 = Instant::now();
    if !cfg.enabled {
        return ScreenContext {
            app: frontmost_app_name(),
            hints: vec![],
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let app = frontmost_app_name();
    if is_app_denied(&app, cfg) {
        return ScreenContext {
            app,
            hints: vec![],
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let pid = frontmost_app_pid();
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("ff-ax-ctx".into())
        .spawn(move || {
            let (field, title) = read_field_and_title(pid);
            let _ = tx.send((field, title));
        })
        .ok();

    let timeout = Duration::from_millis(cfg.timeout_ms.max(10));
    let (field, title) = rx.recv_timeout(timeout).unwrap_or_default();
    let hints = extract_hints(&field, &title, &app, known_terms, 100);
    ScreenContext {
        app,
        hints,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn read_field_and_title(pid: i32) -> (String, String) {
    if pid <= 0 {
        return (String::new(), String::new());
    }
    unsafe {
        let app_el = CfOwned(AXUIElementCreateApplication(pid));
        if app_el.0.is_null() {
            return (String::new(), String::new());
        }
        let title = ax_copy_attr(app_el.0 as AXUIElementRef, "AXFocusedWindow")
            .ok()
            .and_then(|w| ax_attr_string(w.0 as AXUIElementRef, "AXTitle"))
            .unwrap_or_default();

        let field = ax_copy_attr(app_el.0 as AXUIElementRef, "AXFocusedUIElement")
            .ok()
            .and_then(|f| {
                let el = f.0 as AXUIElementRef;
                let role = ax_attr_string(el, "AXRole")?;
                if !EDITABLE_ROLES.contains(&role.as_str()) {
                    return None;
                }
                let mut val = ax_attr_string(el, "AXValue")?;
                if val.len() > 4000 {
                    let mut start = val.len() - 4000;
                    while !val.is_char_boundary(start) && start < val.len() {
                        start += 1;
                    }
                    val = val[start..].to_string();
                }
                Some(val)
            })
            .unwrap_or_default();

        (field, title)
    }
}

static RE_TWO_WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b").unwrap());
static RE_HANDLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"@([A-Za-z][A-Za-z0-9_.\-]{1,30})").unwrap());
static RE_EMAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b([A-Za-z][A-Za-z0-9._\-]{1,35})@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}").unwrap());
static RE_TOKEN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Za-z][A-Za-z0-9_]{1,38}\b").unwrap());
static RE_CAMEL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z]*[a-z][A-Z][A-Za-z0-9_]*$").unwrap());
static RE_ALLCAPS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z][A-Z0-9_]{1,}$").unwrap());
static RE_CAP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Z][a-z]{1,}$").unwrap());

const STOP_WORDS: &[&str] = &[
    "the", "and", "for", "with", "from", "that", "this", "have", "what", "when", "where", "which",
    "there", "their", "about", "would", "could", "should", "hello", "thanks", "thank", "please",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january",
    "february", "march", "april", "june", "july", "august", "september", "october", "november",
    "december", "today", "tomorrow", "yesterday", "inbox", "draft", "subject", "message", "untitled",
];

fn is_stop(w: &str) -> bool {
    let low = w.to_lowercase();
    STOP_WORDS.contains(&low.as_str())
}

pub fn extract_hints(
    field: &str,
    title: &str,
    app: &str,
    known: &[String],
    cap: usize,
) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();

    // Always put user dictionary terms first so ASR contextualStrings always knows them!
    for k in known {
        let t = k.trim();
        if !t.is_empty() && seen.insert(t.to_lowercase()) {
            out.push(t.to_string());
            if out.len() >= cap {
                return out;
            }
        }
    }

    let mut push = |cand: &str| {
        let c = cand.trim_matches(|ch: char| ".,;:!?\"'()[]{}".contains(ch));
        if c.len() >= 2 && c.len() <= 40 && !is_stop(c) && seen.insert(c.to_lowercase()) {
            out.push(c.to_string());
        }
    };

    for src in [title, field] {
        for m in RE_TWO_WORD.captures_iter(src) {
            if let Some(pair) = m.get(1) {
                let mut parts = pair.as_str().split(' ');
                if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                    if !is_stop(a) && !is_stop(b) {
                        push(pair.as_str());
                    }
                }
            }
        }
        for m in RE_HANDLE.captures_iter(src) {
            if let Some(h) = m.get(1) {
                push(h.as_str());
            }
        }
        for m in RE_EMAIL.captures_iter(src) {
            if let Some(local) = m.get(1) {
                push(local.as_str());
            }
        }
        for m in RE_TOKEN.find_iter(src) {
            let w = m.as_str();
            if RE_CAMEL.is_match(w) || RE_ALLCAPS.is_match(w) || w.contains('_') {
                push(w);
            } else if RE_CAP.is_match(w) {
                // Only add single capitalized words that appear mid-sentence (not sentence start)
                let start = m.start();
                let prev = src[..start].trim_end();
                if let Some(ch) = prev.chars().last() {
                    if !matches!(ch, '.' | '!' | '?' | '\n' | ':' | ';') {
                        push(w);
                    }
                }
            }
        }
    }

    if !app.is_empty() && !is_stop(app) {
        push(app);
    }

    out.truncate(cap);
    out
}
