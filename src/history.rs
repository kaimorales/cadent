//! WAL-mode SQLite dictation history & stats.

use anyhow::Result;
use chrono::Local;
use rusqlite::{Connection, params};
use std::path::Path;

pub struct History {
    conn: Connection,
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub sessions: i64,
    pub total_words: i64,
    pub avg_latency_ms: f64,
}

impl History {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS transcripts (
                 id          INTEGER PRIMARY KEY AUTOINCREMENT,
                 ts          TEXT NOT NULL,
                 raw         TEXT NOT NULL,
                 final_text  TEXT NOT NULL,
                 words       INTEGER NOT NULL,
                 audio_ms    REAL NOT NULL,
                 asr_ms      REAL NOT NULL,
                 llm_ms      REAL NOT NULL,
                 inject_ms   REAL NOT NULL,
                 total_ms    REAL NOT NULL,
                 asr_engine  TEXT NOT NULL,
                 app         TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_transcripts_ts ON transcripts(ts);",
        )?;
        Ok(Self { conn })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        raw: &str,
        final_text: &str,
        audio_ms: f64,
        asr_ms: f64,
        llm_ms: f64,
        inject_ms: f64,
        total_ms: f64,
        asr_engine: &str,
        app: &str,
    ) -> Result<()> {
        let ts = Local::now().format("%Y-%m-%dT%H:%M:%S").to_string();
        let words = final_text.split_whitespace().count() as i64;
        self.conn.execute(
            "INSERT INTO transcripts (ts, raw, final_text, words, audio_ms, asr_ms, llm_ms, inject_ms, total_ms, asr_engine, app)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![ts, raw, final_text, words, audio_ms, asr_ms, llm_ms, inject_ms, total_ms, asr_engine, app],
        )?;
        Ok(())
    }

    pub fn stats(&self) -> Stats {
        self.conn
            .query_row(
                "SELECT COUNT(*), COALESCE(SUM(words), 0), COALESCE(AVG(total_ms), 0.0) FROM transcripts",
                [],
                |row| {
                    Ok(Stats {
                        sessions: row.get(0)?,
                        total_words: row.get(1)?,
                        avg_latency_ms: row.get(2)?,
                    })
                },
            )
            .unwrap_or_default()
    }
}
