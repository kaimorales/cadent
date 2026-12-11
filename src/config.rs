use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub hotkey: HotkeyConfig,
    pub audio: AudioConfig,
    pub asr: AsrConfig,
    pub llm: LlmConfig,
    pub style: StyleConfig,
    pub context: ContextConfig,
    pub output: OutputConfig,
    pub overlay: OverlayConfig,
    pub dictionary: Vec<DictEntry>,
    pub snippets: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HotkeyConfig {
    /// "push_to_talk" (hold to speak, release to insert) | "toggle" (press to start / stop)
    pub mode: String,
    pub triggers: Vec<String>,
    pub toggle_triggers: Vec<String>,
    pub min_duration_ms: u64,
    pub double_tap_ms: u64,
    pub hardware_only: bool,
}

impl HotkeyConfig {
    pub fn is_toggle_mode(&self) -> bool {
        self.mode.eq_ignore_ascii_case("toggle")
    }

    pub fn mode_code(&self) -> i32 {
        if self.is_toggle_mode() { 1 } else { 0 }
    }

    pub fn primary_trigger(&self) -> String {
        self.triggers
            .first()
            .cloned()
            .unwrap_or_else(|| "fn".into())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub device_name: String,
    pub sample_rate: u32,
    pub max_seconds: u64,
    pub keep_warm_seconds: f64,
    pub preroll_ms: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsrConfig {
    pub engine: String,
    pub locale: String,
    pub parakeet_model_dir: String,
    pub eou_model_dir: String,
    pub nemotron_model_dir: String,
    pub coreml_nemotron_dir: String,
    pub vad_clause_streaming: bool,
    pub vad_pause_ms: u32,
    pub vad_energy_threshold: f32,
    pub threads: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    pub enabled: bool,
    pub model_path: String,
    pub mode: String, // "auto" | "always"
    pub min_words: usize,
    pub max_words: usize,
    pub n_ctx: i32,
    pub threads: i32,
    pub use_mlock: bool,
    pub kv_cache_pin: bool,
    pub spec_draft_max: i32,
    pub disable_thinking: bool,
    pub idle_unload_s: u64,
    pub sanity_min_ratio: f64,
    pub sanity_max_ratio: f64,
    pub sanity_min_overlap: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StyleConfig {
    pub preset: String, // "formal" | "casual" | "very_casual"
    pub rules: String,
    /// Automatically adapt tone & code formatting per frontmost app (Cursor/Xcode -> code, Slack/Messages -> casual)
    pub auto_app_profiles: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    pub enabled: bool,
    pub timeout_ms: u64,
    pub apps_denied: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    pub prefer_ax_insert: bool,
    pub restore_clipboard: bool,
    pub trailing_space: bool,
    pub scrub_unicode: bool,
    pub voice_commands: bool,
    /// Edit-by-Voice: when text is selected and you speak a transform command ("make this concise"), rewrite in place
    pub voice_transform: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayConfig {
    pub position: String, // "bottom" | "left" | "right"
    /// Show quiet 1-line live partial transcript on the floating HUD while speaking
    pub live_preview: bool,
    /// UI theme: "system" | "light" | "dark"
    pub theme: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictEntry {
    pub from: String,
    pub to: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hotkey: HotkeyConfig::default(),
            audio: AudioConfig::default(),
            asr: AsrConfig::default(),
            llm: LlmConfig::default(),
            style: StyleConfig::default(),
            context: ContextConfig::default(),
            output: OutputConfig::default(),
            overlay: OverlayConfig::default(),
            dictionary: vec![DictEntry {
                from: "cadence".into(),
                to: "Cadent".into(),
            }],
            snippets: HashMap::new(),
        }
    }
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            mode: "push_to_talk".into(),
            triggers: vec!["fn".into(), "ralt".into()],
            toggle_triggers: vec![],
            min_duration_ms: 200,
            double_tap_ms: 380,
            hardware_only: false,
        }
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            device_name: String::new(),
            sample_rate: 16_000,
            max_seconds: 300,
            keep_warm_seconds: 30.0,
            preroll_ms: 300,
        }
    }
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            engine: "nemotron-ane".into(),
            locale: "en-US".into(),
            parakeet_model_dir: "parakeet-tdt-0.6b-v3-int8".into(),
            eou_model_dir: "parakeet-realtime-eou-120m-int8".into(),
            nemotron_model_dir: "nemotron-speech-streaming-en-0.6b-int8".into(),
            coreml_nemotron_dir: "nemotron-coreml-int8".into(),
            vad_clause_streaming: true,
            vad_pause_ms: 240,
            vad_energy_threshold: 0.012,
            threads: 6,
        }
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            model_path: "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf".into(),
            mode: "auto".into(),
            min_words: 5,
            max_words: 400,
            n_ctx: 2048,
            threads: 6,
            use_mlock: false,
            kv_cache_pin: true,
            spec_draft_max: 7,
            disable_thinking: true,
            idle_unload_s: 600,
            sanity_min_ratio: 0.35,
            sanity_max_ratio: 1.65,
            sanity_min_overlap: 0.40,
        }
    }
}

impl Default for StyleConfig {
    fn default() -> Self {
        Self {
            preset: "formal".into(),
            rules: String::new(),
            auto_app_profiles: true,
        }
    }
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            timeout_ms: 40,
            apps_denied: vec![
                "1Password".into(),
                "Keychain Access".into(),
                "Terminal".into(),
                "Ghostty".into(),
                "iTerm2".into(),
            ],
        }
    }
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            prefer_ax_insert: false,
            restore_clipboard: true,
            trailing_space: true,
            scrub_unicode: true,
            voice_commands: true,
            voice_transform: true,
        }
    }
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            position: "bottom".into(),
            live_preview: true,
            theme: "system".into(),
        }
    }
}

impl OverlayConfig {
    pub fn position_code(&self) -> i32 {
        match self.position.to_lowercase().as_str() {
            "left" => 1,
            "right" => 2,
            _ => 0,
        }
    }

    pub fn theme_code(&self) -> i32 {
        match self.theme.to_lowercase().as_str() {
            "light" => 1,
            "dark" => 2,
            _ => 0,
        }
    }
}

pub fn config_path() -> PathBuf {
    if let Ok(p) = std::env::var("CADENT_CONFIG") {
        return PathBuf::from(p);
    }
    let local = PathBuf::from("config.toml");
    if local.exists() {
        return local;
    }
    let home_cfg = dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("cadent")
        .join("config.toml");
    home_cfg
}

pub fn data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("CADENT_DATA") {
        return PathBuf::from(p);
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("cadent")
}

pub fn models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("CADENT_MODELS") {
        return PathBuf::from(p);
    }
    let local = PathBuf::from("models");
    if local.exists() {
        return local;
    }
    // When launched as Cadent.app from Finder (cwd = /), prefer <repo>/models beside the bundle if present
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let cand = ancestor.join("models");
            if cand.exists() {
                return cand;
            }
        }
    }
    data_dir().join("models")
}

/// All candidate model directories (local, beside Cadent.app, and Application Support).
pub fn all_model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !dirs.iter().any(|d| d == &p) {
            dirs.push(p);
        }
    };
    if let Ok(p) = std::env::var("CADENT_MODELS") {
        push_unique(PathBuf::from(p));
    }
    push_unique(PathBuf::from("models"));
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let cand = ancestor.join("models");
            if cand.exists() {
                push_unique(cand);
            }
        }
    }
    push_unique(data_dir().join("models"));
    dirs
}

/// Discover all `.gguf` LLM files across candidate model directories (deduplicated by filename).
pub fn discover_gguf_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in all_model_dirs() {
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("gguf")
                    && !out.iter().any(|x: &PathBuf| x.file_name() == p.file_name())
                {
                    out.push(p);
                }
            }
        }
    }
    out.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    out
}

pub fn resolve_model_path(rel_or_abs: &str) -> PathBuf {
    let p = Path::new(rel_or_abs);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    for dir in all_model_dirs() {
        let cand = dir.join(p);
        if cand.exists() {
            return cand;
        }
    }
    models_dir().join(p)
}

impl Config {
    pub fn load_or_create() -> Result<(Self, PathBuf)> {
        let path = config_path();
        if !path.exists() {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).ok();
                }
            }
            let example = Path::new("config.example.toml");
            if example.exists() {
                fs::copy(example, &path).ok();
            } else {
                let default_toml = toml::to_string_pretty(&Config::default())?;
                fs::write(&path, default_toml).ok();
            }
        }
        let cfg = Self::load_from(&path)?;
        Ok((cfg, path))
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Config::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading config at {}", path.display()))?;
        let cfg: Config = toml::from_str(&raw)
            .with_context(|| format!("parsing TOML config at {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let content = toml::to_string_pretty(self)?;
        let tmp = path.with_extension("toml.tmp");
        fs::write(&tmp, content)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn known_terms(&self) -> Vec<String> {
        let mut out = Vec::new();
        for e in &self.dictionary {
            let t = e.to.trim();
            if !t.is_empty() && !out.iter().any(|x| x == t) {
                out.push(t.to_string());
            }
        }
        out
    }
}
