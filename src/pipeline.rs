//! Sub-millisecond deterministic text pipeline + Smart LLM Gate + Sanity Guardrails.
//!
//! Uses precompiled Aho-Corasick automatons for O(n) single-pass dictionary & snippet
//! replacement — zero per-utterance regex compilation!

use crate::config::{Config, DictEntry, LlmConfig};
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

static RE_STUTTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b([a-z']+)(?:\s+([a-z']+))?\b").unwrap());
static RE_COMMAND: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|[.,!?;:]\s*)\b(new\s+line|new\s+paragraph)\b[.,!?;:]?\s*").unwrap()
});
static RE_AFTER_NL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n([a-z])").unwrap());
static RE_GREETING_COMMA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(hey|hi|yo|hello)\s*,\s+").unwrap());
static RE_LOWER_I: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bi('(?:m|ll|ve|d))?\b").unwrap());
static RE_SCRATCH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[\s,.;:!?]*\b(?:scratch|undo|delete)\s+that\b[\s,.;:!?]*").unwrap());
static RE_RESTART: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:actually\s+)?(?:let\s+me\s+start\s+over|start\s+over)\b[\s,.;:!?]*")
        .unwrap()
});
static RE_FILLERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(um+|uh+|er+|erm|hmm+|you know|i mean|sort of|kind of|actually wait|wait no|no wait|sorry i meant|actually make that|let me rephrase)\b",
    )
    .unwrap()
});
static RE_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z0-9']+").unwrap());
static RE_LIST_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\d+)[.)]\s*(.*)$").unwrap());

const INTENTIONAL_REPEATS: &[&str] = &["had", "that", "very", "really", "no"];

/// Precompiled single-pass dictionary + snippet replacer (built once on config load).
pub struct FastPipeline {
    dict_ac: Option<AhoCorasick>,
    dict_replacements: Vec<String>,
    snip_ac: Option<AhoCorasick>,
    snip_replacements: Vec<String>,
    voice_commands: bool,
    scrub_unicode: bool,
    preset: String,
}

impl FastPipeline {
    pub fn from_config(cfg: &Config) -> Self {
        let (dict_ac, dict_replacements) = compile_dict(&cfg.dictionary);
        let (snip_ac, snip_replacements) = compile_snippets(&cfg.snippets);
        Self {
            dict_ac,
            dict_replacements,
            snip_ac,
            snip_replacements,
            voice_commands: cfg.output.voice_commands,
            scrub_unicode: cfg.output.scrub_unicode,
            preset: cfg.style.preset.clone(),
        }
    }

    /// Pre-LLM deterministic cleanup (<0.05 ms).
    pub fn prepare(&self, raw: &str, known: &[String]) -> String {
        if raw.trim().is_empty() {
            return String::new();
        }
        let mut s = raw.trim().to_string();
        if RE_RESTART.is_match(&s) {
            if let Some(last) = RE_RESTART.find_iter(&s).last() {
                let tail = s[last.end()..].trim();
                if !tail.is_empty() {
                    s = tail.to_string();
                }
            }
        }
        if RE_SCRATCH.is_match(&s) {
            s = apply_scratch_that(&s, known);
            if s.is_empty() {
                return String::new();
            }
        }
        s = destutter(&s);
        if self.voice_commands && s.to_lowercase().contains("new") {
            s = apply_voice_commands(&s);
        }
        s = self.apply_dictionary(&s);
        s.trim().to_string()
    }

    /// Post-LLM (or plain fast-path) deterministic finish (<0.05 ms).
    pub fn finish(&self, text: &str) -> String {
        if text.trim().is_empty() {
            return String::new();
        }
        let mut s = apply_preset(text, &self.preset);
        s = self.apply_dictionary(&s);
        s = self.apply_snippets(&s);
        if self.scrub_unicode {
            s = scrub_unicode(&s);
        }
        s.trim().to_string()
    }

    pub fn apply_dictionary(&self, text: &str) -> String {
        let Some(ac) = &self.dict_ac else {
            return text.to_string();
        };
        replace_whole_words(ac, &self.dict_replacements, text, false)
    }

    pub fn apply_snippets(&self, text: &str) -> String {
        let Some(ac) = &self.snip_ac else {
            return text.to_string();
        };
        replace_whole_words(ac, &self.snip_replacements, text, true)
    }
}

fn compile_dict(entries: &[DictEntry]) -> (Option<AhoCorasick>, Vec<String>) {
    let mut patterns = Vec::new();
    let mut repls = Vec::new();
    let mut seen = HashSet::new();

    // Sort longest first (combined with LeftmostLongest) so "pit housing" beats "pit"
    let mut pairs: Vec<(String, String)> = Vec::new();
    for e in entries {
        let f = e.from.trim();
        let t = e.to.trim();
        if !f.is_empty() && !t.is_empty() {
            pairs.push((f.to_string(), t.to_string()));
            // Also normalize canonical casing of `to` itself
            pairs.push((t.to_string(), t.to_string()));
        }
    }
    pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    for (from, to) in pairs {
        if seen.insert(from.to_lowercase()) {
            patterns.push(from);
            repls.push(to);
        }
    }
    if patterns.is_empty() {
        return (None, vec![]);
    }
    let ac = AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .match_kind(MatchKind::LeftmostLongest)
        .build(&patterns)
        .ok();
    (ac, repls)
}

fn compile_snippets(
    snippets: &std::collections::HashMap<String, String>,
) -> (Option<AhoCorasick>, Vec<String>) {
    let mut pairs: Vec<(&String, &String)> = snippets.iter().collect();
    pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    let mut patterns = Vec::new();
    let mut repls = Vec::new();
    for (k, v) in pairs {
        let kt = k.trim();
        if !kt.is_empty() {
            patterns.push(kt.to_string());
            repls.push(v.clone());
        }
    }
    if patterns.is_empty() {
        return (None, vec![]);
    }
    let ac = AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .match_kind(MatchKind::LeftmostLongest)
        .build(&patterns)
        .ok();
    (ac, repls)
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn replace_whole_words(
    ac: &AhoCorasick,
    repls: &[String],
    text: &str,
    swallow_trailing_dot: bool,
) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 16);
    let mut last = 0usize;
    for m in ac.find_iter(text) {
        let s = m.start();
        let mut e = m.end();
        let left_ok = s == 0 || !is_word_byte(bytes[s - 1]);
        let right_ok = e == bytes.len() || !is_word_byte(bytes[e]);
        if !left_ok || !right_ok {
            continue;
        }
        if swallow_trailing_dot && e < bytes.len() && bytes[e] == b'.' {
            e += 1;
        }
        out.push_str(&text[last..s]);
        out.push_str(&repls[m.pattern().as_usize()]);
        last = e;
    }
    if last == 0 {
        return text.to_string();
    }
    out.push_str(&text[last..]);
    out
}

/// Collapse back-to-back 1–3 word stutters ("can you can you" -> "can you", "the the" -> "the").
pub fn destutter(text: &str) -> String {
    let _ = &*RE_STUTTER;
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 2 {
        return text.to_string();
    }
    let mut out: Vec<&str> = Vec::with_capacity(words.len());
    let mut i = 0usize;
    while i < words.len() {
        let mut collapsed = false;
        // Check 3-word, 2-word, 1-word consecutive repeats
        for n in (1..=3).rev() {
            if i + 2 * n <= words.len() {
                let mut same = true;
                for k in 0..n {
                    if !words[i + k].eq_ignore_ascii_case(words[i + n + k]) {
                        same = false;
                        break;
                    }
                }
                if same {
                    let is_intentional = n == 1
                        && INTENTIONAL_REPEATS
                            .contains(&words[i].trim_matches(|c: char| !c.is_alphabetic()).to_lowercase().as_str());
                    if !is_intentional {
                        // Emit one copy and skip all consecutive repeats
                        for k in 0..n {
                            out.push(words[i + k]);
                        }
                        i += 2 * n;
                        while i + n <= words.len() {
                            let mut more = true;
                            for k in 0..n {
                                if !words[i + k].eq_ignore_ascii_case(out[out.len() - n + k]) {
                                    more = false;
                                    break;
                                }
                            }
                            if more {
                                i += n;
                            } else {
                                break;
                            }
                        }
                        collapsed = true;
                        break;
                    }
                }
            }
        }
        if !collapsed {
            out.push(words[i]);
            i += 1;
        }
    }
    out.join(" ")
}

fn apply_voice_commands(text: &str) -> String {
    let replaced = RE_COMMAND.replace_all(text, |caps: &regex::Captures| {
        let cmd = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        if cmd.to_lowercase().contains("paragraph") {
            "\n\n"
        } else {
            "\n"
        }
    });
    let capped = RE_AFTER_NL.replace_all(&replaced, |caps: &regex::Captures| {
        format!("\n{}", caps[1].to_uppercase())
    });
    capped.trim_matches(' ').to_string()
}

fn apply_preset(text: &str, preset: &str) -> String {
    if preset == "formal" {
        return text.to_string();
    }
    let mut s = text.trim().to_string();
    if preset == "casual" || preset == "very_casual" {
        if s.ends_with('.') && !s.ends_with("...") {
            s.pop();
        }
        s = s.replace(".\n", "\n");
        s = RE_GREETING_COMMA.replace(&s, "$1 ").into_owned();
    }
    if preset == "very_casual" {
        s = s.to_lowercase();
        s = RE_LOWER_I
            .replace_all(&s, |caps: &regex::Captures| {
                let tail = caps.get(1).map(|m| m.as_str()).unwrap_or("");
                format!("I{tail}")
            })
            .into_owned();
    }
    s
}

/// Deterministic in-dictation "scratch that" / "undo that" / "delete that".
pub fn apply_scratch_that(text: &str, known: &[String]) -> String {
    let mut cur = text.to_string();
    while let Some(m) = RE_SCRATCH.find(&cur) {
        let before = &cur[..m.start()];
        let after = &cur[m.end()..];
        let boundary_idx = before
            .rfind(['.', '!', '?', '\n'])
            .map(|i| i + 1)
            .unwrap_or(0);
        let head = before[..boundary_idx].trim_end();
        let frag_words: Vec<&str> = before[boundary_idx..].split_whitespace().collect();
        let after_words: Vec<String> = after.split_whitespace().map(|s| s.to_string()).collect();

        if after_words.is_empty() {
            return head.trim().to_string();
        }
        let count = after_words.len();
        let keep_n = frag_words.len().saturating_sub(count);
        let kept = &frag_words[..keep_n];
        let dropped = &frag_words[keep_n..];

        let mut repl = after_words;
        if !kept.is_empty()
            && !dropped.is_empty()
            && dropped[0].chars().next().is_some_and(|c| c.is_lowercase())
        {
            let first = &repl[0];
            let bare = first.trim_matches(|c: char| ".,;:!?\"'".contains(c));
            let keep_cap = bare == "I"
                || bare.starts_with("I'")
                || (bare.len() > 1 && bare.chars().all(|c| !c.is_lowercase()))
                || known.iter().any(|k| k.eq_ignore_ascii_case(bare));
            if !keep_cap {
                let mut chs = first.chars();
                if let Some(c) = chs.next() {
                    repl[0] = format!("{}{}", c.to_lowercase(), chs.as_str());
                }
            }
        }
        let mut body_parts: Vec<String> = kept.iter().map(|s| s.to_string()).collect();
        body_parts.extend(repl);
        let body = body_parts.join(" ");
        cur = if head.is_empty() {
            body
        } else {
            format!("{head} {body}")
        };
    }
    cur.trim().to_string()
}

pub fn scrub_unicode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            // Invisible junk
            '\u{200B}' | '\u{2060}' | '\u{2061}' | '\u{2062}' | '\u{2063}' | '\u{2064}'
            | '\u{FEFF}' | '\u{00AD}' | '\u{180E}' | '\u{200E}' | '\u{200F}' => {}
            // Exotic spaces -> plain ASCII space
            '\u{00A0}' | '\u{202F}' | '\u{2007}' | '\u{2008}' | '\u{2009}' | '\u{200A}'
            | '\u{2002}' | '\u{2003}' | '\u{2004}' | '\u{2005}' | '\u{2006}' | '\u{205F}'
            | '\u{3000}' => out.push(' '),
            // Curly quotes & dashes -> plain ASCII
            '‘' | '’' | '‚' | '‛' | '′' => out.push('\''),
            '“' | '”' | '„' | '‟' | '″' | '«' | '»' => out.push('"'),
            '–' | '—' | '―' | '−' => out.push('-'),
            '…' => out.push_str("..."),
            '⁄' => out.push('/'),
            _ => out.push(ch),
        }
    }
    out
}

/// Smart Gate: decides in microseconds whether an utterance genuinely benefits from LLM cleanup.
/// In "auto" mode, short/clean dictations bypass the LLM entirely (0ms LLM cost!).
pub fn should_run_llm(text: &str, cfg: &LlmConfig) -> bool {
    if !cfg.enabled {
        return false;
    }
    let words = text.split_whitespace().count();
    if words < cfg.min_words || words > cfg.max_words {
        return false;
    }
    if cfg.mode.eq_ignore_ascii_case("always") {
        return true;
    }
    // "auto" mode: trigger LLM if utterance contains speech disfluencies, self-correction cues,
    // is long enough to need punctuation/structure (>= 12 words), or lacks terminal punctuation.
    if RE_FILLERS.is_match(text) {
        return true;
    }
    if words >= 12 {
        return true;
    }
    let trimmed = text.trim();
    let has_end_punct = trimmed.ends_with(['.', '?', '!', ':']);
    let starts_upper = trimmed.chars().next().is_some_and(|c| c.is_uppercase());
    !has_end_punct || !starts_upper
}

/// Deterministic guardrails on LLM output. Returns None if the model drifted/refused/hallucinated.
pub fn sanity_check(original: &str, raw_out: &str, cfg: &LlmConfig) -> Option<String> {
    let mut out = raw_out.trim().to_string();
    if out.is_empty() {
        return None;
    }
    // Unwrap accidental code fences or outer quotes
    if out.starts_with("```") {
        if let Some(nl) = out.find('\n') {
            out = out[nl + 1..].to_string();
        }
        if let Some(stripped) = out.strip_suffix("```") {
            out = stripped.trim().to_string();
        }
    }
    if out.len() >= 2
        && ((out.starts_with('"') && out.ends_with('"'))
            || (out.starts_with('\'') && out.ends_with('\'')))
    {
        out = out[1..out.len() - 1].trim().to_string();
    }
    if out.is_empty() {
        return None;
    }

    let low = out.to_lowercase();
    let orig_low = original.to_lowercase();
    // Always reject explicit meta-commentary prefixes
    for bad in ["cleaned text", "edited text", "as an ai"] {
        if low.starts_with(bad) {
            return None;
        }
    }
    // Reject conversational chatbot replies / refusals ONLY when the speaker didn't say them!
    // (Prevents false positives on legitimate dictation like "I can't make it to lunch.")
    for bad in [
        "here is",
        "here's",
        "sure,",
        "sure!",
        "certainly",
        "of course",
        "i cannot",
        "i can't",
        "i'm sorry",
    ] {
        let stem = bad.trim_end_matches(|c| c == ',' || c == '!');
        if low.starts_with(bad) && !orig_low.contains(stem) {
            return None;
        }
    }

    // Reject empty or fabricated numbered list items
    let orig_words: HashSet<String> = RE_WORD
        .find_iter(&original.to_lowercase())
        .map(|m| m.as_str().to_string())
        .collect();
    for line in out.lines() {
        if let Some(caps) = RE_LIST_LINE.captures(line) {
            let body = caps.get(2).map(|m| m.as_str()).unwrap_or("").trim();
            if body.is_empty() {
                return None;
            }
            let b_words: Vec<String> = RE_WORD
                .find_iter(&body.to_lowercase())
                .map(|m| m.as_str().to_string())
                .collect();
            if !b_words.is_empty() {
                let grounded = b_words.iter().filter(|w| orig_words.contains(*w)).count();
                if (grounded as f64) / (b_words.len() as f64) < 0.55 {
                    return None;
                }
            }
        }
    }

    // Length bounds
    let ratio = (out.len() as f64) / (original.len().max(1) as f64);
    if ratio < cfg.sanity_min_ratio || ratio > cfg.sanity_max_ratio {
        return None;
    }

    // Content-word overlap floor (catches models that reply to a question instead of editing it)
    let src_content: HashSet<String> = orig_words.into_iter().filter(|w| w.len() > 3).collect();
    if src_content.len() >= 4 {
        let out_content: HashSet<String> = RE_WORD
            .find_iter(&low)
            .map(|m| m.as_str().to_string())
            .filter(|w| w.len() > 3)
            .collect();
        let shared = src_content.intersection(&out_content).count();
        let overlap = (shared as f64) / (src_content.len() as f64);
        if overlap < cfg.sanity_min_overlap {
            return None;
        }
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_destutter_and_scratch() {
        assert_eq!(destutter("can you can you send the the deck"), "can you send the deck");
        assert_eq!(destutter("that that was very very good"), "that that was very very good");
        assert_eq!(
            apply_scratch_that("send the deck tonight scratch that tomorrow", &[]),
            "send the deck tomorrow"
        );
        let pipe = FastPipeline::from_config(&Config::default());
        assert_eq!(
            pipe.prepare("we should probably um actually let me start over ship Monday", &[]),
            "ship Monday"
        );
    }

    #[test]
    fn test_sanity_rejects_chatbot_reply() {
        let cfg = LlmConfig::default();
        let orig = "Can you send the deck to Sarah before Friday?";
        assert!(sanity_check(orig, "Sure! I will send it right away.", &cfg).is_none());
        assert!(sanity_check(orig, "I can't help with that request.", &cfg).is_none());
        assert_eq!(
            sanity_check(orig, "Can you send the deck to Sarah before Friday?", &cfg).as_deref(),
            Some("Can you send the deck to Sarah before Friday?")
        );
        // Legitimate dictation starting with "I can't" must NOT be falsely rejected
        let valid_cant = "um I can't think of any field that they are not involved in";
        assert_eq!(
            sanity_check(
                valid_cant,
                "I can't think of any field that they are not involved in.",
                &cfg
            )
            .as_deref(),
            Some("I can't think of any field that they are not involved in.")
        );
    }
}
