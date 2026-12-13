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
    Regex::new(r"(?i)(?:^|[.,!?;:]\s*)\b(new\s+line|new\s+paragraph|bullet\s+point)\b[.,!?;:]?\s*")
        .unwrap()
});
static RE_ISOLATED_FILLER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:um+|uh+|er+|erm|hmm+)\b[,.]?").unwrap()
});
static RE_SELF_CORRECT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:wait[\s,.;:!?]+(?:no|actually)|no[\s,.;:!?]+(?:wait|actually)|actually[\s,.;:!?]+(?:wait|no|never\s*mind)|make\s+that|sorry[\s,.;:!?]+i\s+meant|i\s+meant|let\s+me\s+rephrase|or\s+rather|never\s*mind)\b",
    )
    .unwrap()
});
static RE_CODE_EXT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b([a-z0-9_\-]+)\s+dot\s+(rs|ts|tsx|js|jsx|py|go|cpp|hpp|c|h|m|mm|md|json|toml|yaml|yml|sql|sh|css|html|swift|txt)\b")
        .unwrap()
});
static RE_CODE_FLAG: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bdash\s+dash\s+([a-z][a-z0-9\-]*)\b").unwrap()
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
static RE_CLAUSE_CORRECT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)([.!?]?)\s*(?:\b(?:and|or|but|so|um+|uh+)\b[\s,]*)*\b(?:wait[\s,.;:!?]+(?:no|actually)|no[\s,.;:!?]+(?:wait|actually)|actually[\s,.;:!?]+(?:wait|no))(?:\s*,\s*(?:actually|no|wait)|\s+(?:actually|no|wait))*\b[\s,.;:!?]*",
    )
    .unwrap()
});
static RE_FILLERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(um+|uh+|er+|erm|hmm+|you know|i mean|sort of|kind of|actually[\s,.;:!?]+(?:wait|no)|wait[\s,.;:!?]+(?:no|actually)|no[\s,.;:!?]+(?:wait|actually)|sorry[\s,.;:!?]+i meant|actually[\s,.;:!?]+make that|let me rephrase)\b",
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
        if RE_CLAUSE_CORRECT.is_match(&s) {
            s = apply_clause_self_correction(&s);
        }
        s = destutter(&s);
        if self.voice_commands {
            let low = s.to_lowercase();
            if low.contains("new") || low.contains("bullet") {
                s = apply_voice_commands(&s);
            }
        }
        s = self.apply_dictionary(&s);
        if !known.is_empty() {
            s = apply_context_terms(&s, known);
        }
        s.trim().to_string()
    }

    /// Post-LLM (or plain fast-path) deterministic finish (<0.05 ms).
    pub fn finish(&self, text: &str) -> String {
        self.finish_with_style(text, &self.preset, &[], false)
    }

    /// Post-LLM deterministic finish with per-app style preset, screen terms, and optional code mode.
    pub fn finish_with_style(
        &self,
        text: &str,
        preset: &str,
        context_terms: &[String],
        code_mode: bool,
    ) -> String {
        if text.trim().is_empty() {
            return String::new();
        }
        let mut s = apply_preset(text, preset);
        if code_mode {
            s = apply_code_formatting(&s);
        }
        s = self.apply_dictionary(&s);
        if !context_terms.is_empty() {
            s = apply_context_terms(&s, context_terms);
        }
        s = self.apply_snippets(&s);
        if self.scrub_unicode {
            s = scrub_unicode(&s);
        }
        s.trim().to_string()
    }

    /// Fast deterministic cleanup for short utterances that bypass the LLM (< min_words).
    pub fn clean_short_fast(&self, text: &str) -> String {
        let stripped = RE_ISOLATED_FILLER.replace_all(text, " ");
        let collapsed: String = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
        let trimmed = collapsed.trim().trim_start_matches([',', ';', ':']).trim();
        if trimmed.is_empty() {
            return text.trim().to_string();
        }
        // Re-capitalize first letter if stripping a leading filler left it lowercase
        let mut chs = trimmed.chars();
        if let Some(first) = chs.next() {
            if first.is_lowercase()
                && text.trim().chars().next().is_some_and(|c| c.is_uppercase())
            {
                return format!("{}{}", first.to_uppercase(), chs.as_str());
            }
        }
        trimmed.to_string()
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
        let cmd = caps.get(1).map(|m| m.as_str()).unwrap_or("").to_lowercase();
        if cmd.contains("paragraph") {
            "\n\n"
        } else if cmd.contains("bullet") {
            "\n- "
        } else {
            "\n"
        }
    });
    let capped = RE_AFTER_NL.replace_all(&replaced, |caps: &regex::Captures| {
        format!("\n{}", caps[1].to_uppercase())
    });
    capped.trim_matches(' ').to_string()
}

/// Code-editor deterministic formatting ("engine dot rs" -> "engine.rs", "dash dash release" -> "--release").
pub fn apply_code_formatting(text: &str) -> String {
    let s1 = RE_CODE_EXT.replace_all(text, |caps: &regex::Captures| {
        format!("{}.{}", &caps[1], caps[2].to_lowercase())
    });
    let s2 = RE_CODE_FLAG.replace_all(&s1, |caps: &regex::Captures| {
        format!("--{}", caps[1].to_lowercase())
    });
    s2.into_owned()
}

fn skeleton_norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Sub-millisecond normalized-skeleton matcher: restores exact casing/underscores/camelCase
/// of known dictionary & on-screen terms even when ASR splits them into multiple words
/// (e.g. "core audio" -> "CoreAudio", "handle hot key" -> "handle_hotkey", "c g event tap" -> "CGEventTap").
pub fn apply_context_terms(text: &str, terms: &[String]) -> String {
    if text.is_empty() || terms.is_empty() {
        return text.to_string();
    }
    // Build skeleton -> canonical term map for multi-char special terms (camelCase, snake_case, acronyms, multi-word)
    let mut map: Vec<(String, &str)> = Vec::new();
    for t in terms.iter().take(64) {
        let trimmed = t.trim();
        if trimmed.len() < 4 {
            continue;
        }
        let has_special = trimmed.contains('_')
            || trimmed.contains('-')
            || trimmed.contains(' ')
            || trimmed.chars().skip(1).any(|c| c.is_uppercase())
            || (trimmed.len() >= 3 && trimmed.chars().all(|c| !c.is_lowercase()));
        if !has_special {
            continue;
        }
        let sk = skeleton_norm(trimmed);
        if sk.len() >= 5 && !map.iter().any(|(k, _)| k == &sk) {
            map.push((sk, trimmed));
        }
    }
    if map.is_empty() {
        return text.to_string();
    }

    // Tokenize into words preserving exact byte spans so punctuation & whitespace remain intact
    let bytes = text.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            spans.push((start, i));
        } else {
            i += 1;
        }
    }
    if spans.is_empty() {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len() + 16);
    let mut cursor = 0usize;
    let mut wi = 0usize;
    let mut changed = false;

    while wi < spans.len() {
        let mut matched: Option<(usize, &str)> = None;
        // Try 4-word down to 1-word contiguous spans separated only by single spaces/hyphens
        let max_n = (spans.len() - wi).min(4);
        for n in (1..=max_n).rev() {
            let mut gap_ok = true;
            for k in 0..(n - 1) {
                let gap = &text[spans[wi + k].1..spans[wi + k + 1].0];
                if gap != " " && gap != "-" {
                    gap_ok = false;
                    break;
                }
            }
            if !gap_ok {
                continue;
            }
            let raw_span = &text[spans[wi].0..spans[wi + n - 1].1];
            let sk = skeleton_norm(raw_span);
            if let Some((_, canon)) = map.iter().find(|(k, _)| k == &sk) {
                if raw_span != *canon {
                    matched = Some((n, *canon));
                    break;
                } else {
                    // Already exact match — advance past this span
                    matched = Some((n, raw_span));
                    break;
                }
            }
        }
        if let Some((n, repl)) = matched {
            let start = spans[wi].0;
            let end = spans[wi + n - 1].1;
            if &text[start..end] != repl {
                changed = true;
            }
            out.push_str(&text[cursor..start]);
            out.push_str(repl);
            cursor = end;
            wi += n;
        } else {
            wi += 1;
        }
    }
    if !changed {
        return text.to_string();
    }
    out.push_str(&text[cursor..]);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppProfile {
    Code,
    Chat,
    Prose,
}

/// Automatically classifies the frontmost macOS app for context-aware style & formatting.
pub fn classify_app(app_name: &str) -> AppProfile {
    let low = app_name.trim().to_lowercase();
    if matches!(
        low.as_str(),
        "cursor"
            | "code"
            | "visual studio code"
            | "xcode"
            | "zed"
            | "ghostty"
            | "terminal"
            | "iterm2"
            | "warp"
            | "alacritty"
            | "kitty"
            | "wezterm"
            | "intellij idea"
            | "rustrover"
            | "pycharm"
            | "antigravity"
    ) {
        AppProfile::Code
    } else if matches!(
        low.as_str(),
        "slack" | "discord" | "messages" | "whatsapp" | "telegram" | "signal" | "microsoft teams"
    ) {
        AppProfile::Chat
    } else {
        AppProfile::Prose
    }
}

/// Detect when a user with highlighted text is speaking an edit/transform command
/// (e.g. "make this more concise", "turn this into bullet points", "translate this to Spanish").
pub fn is_transform_instruction(spoken: &str, selected_text: &str) -> bool {
    let sel_words = selected_text.split_whitespace().count();
    let spk_words = spoken.split_whitespace().count();
    if sel_words < 3 || spk_words < 2 || spk_words > 24 {
        return false;
    }
    let low = spoken.trim().to_lowercase();
    const PREFIXES: &[&str] = &[
        "make this ",
        "make it ",
        "rewrite this",
        "rewrite it",
        "rephrase this",
        "rephrase it",
        "summarize this",
        "summarize it",
        "shorten this",
        "shorten it",
        "condense this",
        "expand this",
        "elaborate on this",
        "translate this",
        "translate it",
        "fix this",
        "fix the grammar",
        "polish this",
        "clean this up",
        "clean up this",
        "turn this into ",
        "convert this to ",
        "convert this into ",
        "format this as ",
        "reply to this",
        "draft a reply",
        "respond to this",
        "explain this",
        "simplify this",
        "bulletize this",
        "make these ",
    ];
    PREFIXES.iter().any(|p| low.starts_with(p))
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

/// Deterministic cross-sentence / clause-restart self-correction (e.g.
/// `"okay, let's push to main branch. And wait, no, actually let's push to dev branch."`
/// -> `"okay, let's push to dev branch."`).
/// Leaves single-word / short-phrase swaps (like `"Monday wait no Wednesday"`) untouched for the LLM.
pub fn apply_clause_self_correction(text: &str) -> String {
    let mut cur = text.to_string();
    for _ in 0..4 {
        let Some(caps) = RE_CLAUSE_CORRECT.captures(&cur) else {
            break;
        };
        let Some(m) = caps.get(0) else {
            break;
        };
        let had_sent_end = caps.get(1).is_some_and(|g| !g.as_str().is_empty());
        let before_raw = cur[..m.start()]
            .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':'));
        let after = cur[m.end()..].trim_start();
        if before_raw.is_empty() || after.is_empty() {
            break;
        }
        let after_words: Vec<&str> = RE_WORD.find_iter(after).map(|w| w.as_str()).collect();
        if after_words.len() < 2 {
            // Single-word swap (e.g. "Saturday, wait no Sunday") — let the LLM resolve it.
            break;
        }

        // Locate the start of the immediately preceding sentence in `before_raw`
        let sent_start = before_raw
            .rfind(['.', '!', '?', '\n'])
            .map(|i| {
                let mut p = i + 1;
                while p < before_raw.len() && before_raw.as_bytes()[p].is_ascii_whitespace() {
                    p += 1;
                }
                p
            })
            .unwrap_or(0);
        let prev_sent = &before_raw[sent_start..];
        let first_after = after_words[0].to_lowercase();

        // 1. Anchor splice: if the replacement restarts on a word from the abandoned sentence
        //    (e.g. "okay, let's push to main branch" + "let's push to dev branch"),
        //    splice directly at that anchor so prefixes like "okay, " are preserved!
        let mut anchor_byte: Option<usize> = None;
        let prev_matches: Vec<regex::Match<'_>> = RE_WORD.find_iter(prev_sent).collect();
        for (idx, wm) in prev_matches.iter().enumerate().rev() {
            let remaining_words = prev_matches.len() - idx;
            if remaining_words >= 2 && wm.as_str().eq_ignore_ascii_case(&first_after) {
                anchor_byte = Some(sent_start + wm.start());
                break;
            }
        }

        if let Some(pos) = anchor_byte {
            let preserve_upper = before_raw[pos..]
                .chars()
                .next()
                .is_some_and(|c| c.is_uppercase());
            let mut repl = after.to_string();
            if preserve_upper {
                let mut chs = repl.chars();
                if let Some(c) = chs.next() {
                    if c.is_lowercase() {
                        repl = format!("{}{}", c.to_uppercase(), chs.as_str());
                    }
                }
            }
            cur = format!("{}{}", &before_raw[..pos], repl);
            continue;
        }

        // 2. Full cross-sentence replacement: `. [And] wait, no, [actually] <>=3-word sentence>`
        if had_sent_end && after_words.len() >= 3 {
            let head = before_raw[..sent_start].trim_end();
            let mut repl = after.to_string();
            let mut chs = repl.chars();
            if let Some(c) = chs.next() {
                if c.is_lowercase() {
                    repl = format!("{}{}", c.to_uppercase(), chs.as_str());
                }
            }
            cur = if head.is_empty() {
                repl
            } else {
                format!("{head} {repl}")
            };
            continue;
        }

        // Not a clause/sentence restart — leave for the LLM.
        break;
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

/// True if the text contains a self-correction, restart, or undo cue (punctuation-tolerant,
/// e.g. `"wait, no"`, `"no, wait"`, `"actually, no"`, `"wait, actually"`, `"scratch that"`, `"start over"`).
pub fn has_self_correction_or_restart(text: &str) -> bool {
    RE_SELF_CORRECT.is_match(text) || RE_RESTART.is_match(text) || RE_SCRATCH.is_match(text)
}

/// Smart Gate: decides in microseconds whether an utterance genuinely benefits from LLM cleanup.
/// In "auto" mode, short/clean dictations bypass the LLM entirely (0ms LLM cost!), while even
/// 3-4 word self-corrections ("Tuesday wait no Thursday") still get resolved by the LLM!
pub fn should_run_llm(text: &str, cfg: &LlmConfig) -> bool {
    if !cfg.enabled {
        return false;
    }
    let words = text.split_whitespace().count();
    if words > cfg.max_words {
        return false;
    }
    // Always let self-corrections >= 3 words through (e.g. "Tuesday wait no Thursday")
    if words >= 3 && has_self_correction_or_restart(text) {
        return true;
    }
    if words < cfg.min_words {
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
    // Reject leaked app/screen metadata markers if they were not spoken
    for leaked in ["app:", "screen terms:"] {
        if low.contains(leaked) && !orig_low.contains(leaked) {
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

    // Length bounds & content-word grounding (catches chatbot replies/hallucinations AND silent
    // tail truncation, while still allowing legitimate false-start deletions when disfluency or
    // self-correction cues are actually present in the input).
    const DISCOURSE_FILLERS: &[&str] = &[
        "know", "mean", "like", "basically", "literally", "actually", "right", "okay", "yeah",
        "well", "just", "sort", "kind", "really", "wait",
    ];
    let ratio = (out.len() as f64) / (original.len().max(1) as f64);
    let orig_word_list: Vec<String> = RE_WORD
        .find_iter(&orig_low)
        .map(|m| m.as_str().to_string())
        .collect();
    let src_content: HashSet<String> = orig_words
        .into_iter()
        .filter(|w| w.len() > 3 && !DISCOURSE_FILLERS.contains(&w.as_str()))
        .collect();
    let out_content: HashSet<String> = RE_WORD
        .find_iter(&low)
        .map(|m| m.as_str().to_string())
        .filter(|w| w.len() > 3 && !DISCOURSE_FILLERS.contains(&w.as_str()))
        .collect();
    let shared = src_content.intersection(&out_content).count();
    let out_grounding = if out_content.is_empty() {
        1.0
    } else {
        (shared as f64) / (out_content.len() as f64)
    };
    let src_overlap = if src_content.is_empty() {
        1.0
    } else {
        (shared as f64) / (src_content.len() as f64)
    };

    let allow_aggressive_trim =
        has_self_correction_or_restart(original) || RE_FILLERS.is_match(original);

    let min_ratio = if allow_aggressive_trim && out_grounding >= 0.75 {
        cfg.sanity_min_ratio.min(0.20)
    } else if !allow_aggressive_trim {
        cfg.sanity_min_ratio.max(0.55)
    } else {
        cfg.sanity_min_ratio
    };
    if ratio < min_ratio || ratio > cfg.sanity_max_ratio {
        return None;
    }

    if src_content.len() >= 4 {
        let ok_overlap = if allow_aggressive_trim {
            src_overlap >= cfg.sanity_min_overlap
                || (out_content.len() >= 2 && out_grounding >= 0.65)
        } else {
            src_overlap >= cfg.sanity_min_overlap.max(0.65)
        };
        if !ok_overlap {
            return None;
        }
    }

    // Tail-preservation guardrail: even in self-corrections, the END of the utterance is the
    // final intended version. Reject outputs that drop the entire trailing clause (e.g. a small
    // model emitting EOS right after '?' or chopping a trailing clause like "because I don't know").
    if orig_word_list.len() >= 6 && !out_content.is_empty() {
        const NUMBER_WORDS: &[&str] = &[
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
            "eighty", "ninety", "hundred", "thousand", "million", "billion", "dollars", "cents",
            "percent",
        ];
        let tail_substantive: Vec<&str> = orig_word_list
            .iter()
            .rev()
            .map(|s| s.as_str())
            .filter(|w| w.len() > 3 && !DISCOURSE_FILLERS.contains(w))
            .take(2)
            .collect();
        if tail_substantive.len() == 2 {
            let out_has_digit = out.chars().any(|c| c.is_ascii_digit());
            let tail_is_numeric =
                out_has_digit && tail_substantive.iter().any(|w| NUMBER_WORDS.contains(w));
            if !tail_is_numeric && tail_substantive.iter().all(|w| !out_content.contains(*w)) {
                return None;
            }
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
        // Leaked prompt context metadata must never pass sanity_check
        assert!(
            sanity_check(
                "the best possible model that could be ran on this laptop is",
                "The best possible model that could be RAN on this laptop is App: Antigravity (code).",
                &cfg
            )
            .is_none()
        );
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
        // Legitimate false-start deletion must NOT be falsely rejected when output is well-grounded
        let false_start = "um well I think maybe probably someone you know wait someone has to do it and be able to do it right";
        assert_eq!(
            sanity_check(
                false_start,
                "Someone has to do it and be able to do it right.",
                &cfg
            )
            .as_deref(),
            Some("Someone has to do it and be able to do it right.")
        );
    }

    #[test]
    fn test_context_skeleton_and_code_mode() {
        let terms = vec![
            "CoreAudio".into(),
            "CGEventTap".into(),
            "handle_hotkey".into(),
            "Metal Flash Attention".into(),
        ];
        assert_eq!(
            apply_context_terms("we fixed core audio and handle hot key for c g event tap", &terms),
            "we fixed CoreAudio and handle_hotkey for CGEventTap"
        );
        assert_eq!(
            apply_code_formatting("open engine dot rs and run dash dash release"),
            "open engine.rs and run --release"
        );
        assert!(is_transform_instruction(
            "Make this more concise",
            "We should probably think about scheduling a meeting sometime next week."
        ));
        assert!(!is_transform_instruction("Thursday", "Tuesday"));
        let pipe = FastPipeline::from_config(&Config::default());
        assert_eq!(pipe.clean_short_fast("Um, sounds good."), "Sounds good.");
    }

    #[test]
    fn test_punctuation_tolerant_self_correction_and_truncation_guard() {
        let cfg = LlmConfig::default();

        // Comma-punctuated self-corrections from streaming ASR must be recognized
        assert!(has_self_correction_or_restart(
            "okay, let's push to main branch. And wait, no, actually let's push to dev branch."
        ));
        assert!(has_self_correction_or_restart("Wait, actually let's use Rust."));
        assert!(has_self_correction_or_restart("Actually, no, keep it local."));
        assert!(!has_self_correction_or_restart(
            "We shipped the release yesterday. Now let's monitor the error rate."
        ));

        // Cross-sentence self-correction output must be accepted
        assert_eq!(
            sanity_check(
                "okay, let's push to main branch. And wait, no, actually let's push to dev branch.",
                "Okay, let's push to dev branch.",
                &cfg
            )
            .as_deref(),
            Some("Okay, let's push to dev branch.")
        );

        // Trailing filler removal & numeric conversion must still pass
        assert_eq!(
            sanity_check(
                "um so like can we push the demo to Monday wait no Wednesday morning you know",
                "Can we push the demo to Wednesday morning?",
                &cfg
            )
            .as_deref(),
            Some("Can we push the demo to Wednesday morning?")
        );
        assert_eq!(
            sanity_check(
                "the budget went from three hundred wait no two hundred dollars down to fifty dollars",
                "The budget went from $200 down to $50.",
                &cfg
            )
            .as_deref(),
            Some("The budget went from $200 down to $50.")
        );

        // Silent truncation of trailing clause or question tail must be rejected
        assert!(
            sanity_check(
                "Is there any way to fix this without making the model bigger because I don't know",
                "Is there any way to fix this without making the model bigger?",
                &cfg
            )
            .is_none()
        );
        assert!(
            sanity_check(
                "Can we check why it sometimes cuts off the last part of a long sentence when I ask a question",
                "Can we check why it sometimes cuts off?",
                &cfg
            )
            .is_none()
        );

        // Deterministic cross-sentence / clause-restart self-correction
        assert_eq!(
            apply_clause_self_correction(
                "okay, let's push to main branch. And wait, no, actually let's push to dev branch."
            ),
            "okay, let's push to dev branch."
        );
        assert_eq!(
            apply_clause_self_correction(
                "We shipped v1 yesterday. Let's push to main. Wait, no, let's switch to dev."
            ),
            "We shipped v1 yesterday. Let's switch to dev."
        );
        assert_eq!(
            apply_clause_self_correction(
                "I wanted to deploy the backend. Wait, no, let's fix the frontend first."
            ),
            "Let's fix the frontend first."
        );
        // Single-word swaps stay untouched for the LLM
        assert_eq!(
            apply_clause_self_correction("Let's go to the movie on Saturday, wait no Sunday."),
            "Let's go to the movie on Saturday, wait no Sunday."
        );
        assert_eq!(
            apply_clause_self_correction(
                "the benchmark dropped latency from five hundred wait no four hundred milliseconds down to sixty milliseconds"
            ),
            "the benchmark dropped latency from five hundred wait no four hundred milliseconds down to sixty milliseconds"
        );
    }
}
