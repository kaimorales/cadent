//! In-process Apple on-device Speech engine (SFSpeechRecognizer via Objective-C FFI).
//!
//! Zero subprocesses, zero JSON pipes, zero base64 PCM encoding.

use crate::asr::{AsrBackend, AsrOutput};
use crate::ffi::{
    FFSpeechEngine, ff_speech_apply_context, ff_speech_auth_status, ff_speech_cancel_session,
    ff_speech_create, ff_speech_destroy, ff_speech_get_partial, ff_speech_push_pcm_f32,
    ff_speech_request_auth, ff_speech_result_free, ff_speech_start_session, ff_speech_stop_session,
    ff_speech_transcribe_pcm_f32, take_c_string, to_cstring,
};
use anyhow::{Result, bail};
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use tracing::info;

pub struct AppleSpeechBackend {
    ptr: *mut FFSpeechEngine,
    sample_rate: i32,
}

unsafe impl Send for AppleSpeechBackend {}

impl AppleSpeechBackend {
    pub fn new(locale: &str, sample_rate: u32) -> Result<Self> {
        let cloc = to_cstring(locale);
        let ptr = unsafe { ff_speech_create(cloc.as_ptr()) };
        if ptr.is_null() {
            bail!("SFSpeechRecognizer unavailable for locale '{locale}'");
        }
        let st = unsafe { ff_speech_auth_status(ptr) };
        if st == 0 {
            let granted = unsafe { ff_speech_request_auth() };
            if granted == -3 {
                unsafe { ff_speech_destroy(ptr) };
                bail!("Apple Speech needs Info.plist NSSpeechRecognitionUsageDescription (launch via Cadent.app)");
            }
            if granted != 1 {
                unsafe { ff_speech_destroy(ptr) };
                bail!("Speech Recognition permission not authorized");
            }
        } else if st == -1 {
            unsafe { ff_speech_destroy(ptr) };
            bail!("Speech Recognition permission denied (enable in System Settings > Privacy & Security)");
        } else if st == -2 {
            unsafe { ff_speech_destroy(ptr) };
            bail!("SFSpeechRecognizer has no on-device support for locale '{locale}'");
        }

        let warm_ms = unsafe { crate::ffi::ff_speech_warmup(ptr) };
        info!("Apple SFSpeechRecognizer ready in-process ({locale}, warm {warm_ms:.0}ms)");
        Ok(Self {
            ptr,
            sample_rate: sample_rate as i32,
        })
    }

    pub fn auth_status_code(locale: &str) -> i32 {
        let cloc = to_cstring(locale);
        let ptr = unsafe { ff_speech_create(cloc.as_ptr()) };
        if ptr.is_null() {
            return -2;
        }
        let st = unsafe { ff_speech_auth_status(ptr) };
        unsafe { ff_speech_destroy(ptr) };
        st
    }
}

fn build_c_vec(hints: &[String]) -> (Vec<CString>, Vec<*const c_char>) {
    let owned: Vec<CString> = hints.iter().take(100).map(|s| to_cstring(s)).collect();
    let ptrs: Vec<*const c_char> = owned.iter().map(|c| c.as_ptr()).collect();
    (owned, ptrs)
}

impl AsrBackend for AppleSpeechBackend {
    fn name(&self) -> &'static str {
        "apple"
    }

    fn start_session(&mut self, context_hints: &[String], await_context: bool) -> Result<()> {
        let (_owned, ptrs) = build_c_vec(context_hints);
        let ok = unsafe {
            ff_speech_start_session(
                self.ptr,
                self.sample_rate,
                if ptrs.is_empty() {
                    std::ptr::null()
                } else {
                    ptrs.as_ptr()
                },
                ptrs.len() as i32,
                if await_context { 1 } else { 0 },
            )
        };
        if ok == 0 {
            bail!("failed to open Apple Speech live session");
        }
        Ok(())
    }

    fn apply_context(&mut self, context_hints: &[String]) {
        let (_owned, ptrs) = build_c_vec(context_hints);
        unsafe {
            ff_speech_apply_context(
                self.ptr,
                if ptrs.is_empty() {
                    std::ptr::null()
                } else {
                    ptrs.as_ptr()
                },
                ptrs.len() as i32,
            )
        };
    }

    fn push_audio(&mut self, samples_16k: &[f32]) {
        if samples_16k.is_empty() {
            return;
        }
        unsafe { ff_speech_push_pcm_f32(self.ptr, samples_16k.as_ptr(), samples_16k.len() as i32) };
    }

    fn current_partial(&self) -> Option<String> {
        unsafe { take_c_string(ff_speech_get_partial(self.ptr)) }
    }

    fn finish_session(&mut self) -> Result<AsrOutput> {
        let mut res = unsafe { ff_speech_stop_session(self.ptr, 4.0) };
        let text = if !res.text.is_null() {
            unsafe { CStr::from_ptr(res.text) }
                .to_string_lossy()
                .trim()
                .to_string()
        } else {
            String::new()
        };
        let err = if !res.error.is_null() {
            unsafe { CStr::from_ptr(res.error) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let status = res.status;
        let finalize_ms = res.finalize_ms;
        unsafe { ff_speech_result_free(&mut res) };

        if status == 2 {
            bail!("Apple Speech session failed: {err}");
        }
        Ok(AsrOutput {
            silent: status == 1 || text.is_empty(),
            text,
            finalize_ms,
            engine: "apple".into(),
        })
    }

    fn cancel_session(&mut self) {
        unsafe { ff_speech_cancel_session(self.ptr) };
    }

    fn transcribe_batch(
        &mut self,
        samples_16k: &[f32],
        context_hints: &[String],
    ) -> Result<AsrOutput> {
        let (_owned, ptrs) = build_c_vec(context_hints);
        let mut res = unsafe {
            ff_speech_transcribe_pcm_f32(
                self.ptr,
                samples_16k.as_ptr(),
                samples_16k.len() as i32,
                self.sample_rate,
                if ptrs.is_empty() {
                    std::ptr::null()
                } else {
                    ptrs.as_ptr()
                },
                ptrs.len() as i32,
                10.0,
            )
        };
        let text = if !res.text.is_null() {
            unsafe { CStr::from_ptr(res.text) }
                .to_string_lossy()
                .trim()
                .to_string()
        } else {
            String::new()
        };
        let finalize_ms = res.finalize_ms;
        let status = res.status;
        unsafe { ff_speech_result_free(&mut res) };
        Ok(AsrOutput {
            silent: status == 1 || text.is_empty(),
            text,
            finalize_ms,
            engine: "apple".into(),
        })
    }
}

impl Drop for AppleSpeechBackend {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ff_speech_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
