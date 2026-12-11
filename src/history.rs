//! WAL-mode SQLite dictation history, analytics, search, and export.

use anyhow::Result;
use chrono::{Duration as ChronoDuration, Local};
use rusqlite::{Connection, params};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;

pub struct History {
    conn: Connection,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Stats {
    pub sessions: i64,
    pub total_words: i64,
    pub avg_latency_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptEntry {
    pub id: i64,
    pub ts: String,
    pub raw: String,
    pub final_text: String,
    pub words: i64,
    pub audio_ms: f64,
    pub asr_ms: f64,
    pub llm_ms: f64,
    pub inject_ms: f64,
    pub total_ms: f64,
    pub asr_engine: String,
    pub app: String,
    pub llm_used: bool,
    pub mode: String,
    pub style: String,
    pub wpm: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DailyWords {
    pub date: String,
    pub label: String,
    pub words: i64,
    pub sessions: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AppStat {
    pub app: String,
    pub sessions: i64,
    pub words: i64,
    pub avg_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct DetailedStats {
    pub sessions: i64,
    pub total_words: i64,
    pub words_today: i64,
    pub words_7d: i64,
    pub avg_latency_ms: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub avg_asr_ms: f64,
    pub avg_llm_ms: f64,
    pub avg_inject_ms: f64,
    pub avg_wpm: f64,
    pub total_audio_min: f64,
    pub time_saved_min: f64,
    pub streak_days: i64,
    pub llm_used_pct: f64,
    pub transforms: i64,
    pub daily: Vec<DailyWords>,
    pub top_apps: Vec<AppStat>,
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
        // Backwards-compatible migrations for existing cadent.db files
        for ddl in [
            "ALTER TABLE transcripts ADD COLUMN llm_used INTEGER NOT NULL DEFAULT 0;",
            "ALTER TABLE transcripts ADD COLUMN mode TEXT NOT NULL DEFAULT 'dictation';",
            "ALTER TABLE transcripts ADD COLUMN style TEXT NOT NULL DEFAULT 'formal';",
        ] {
            let _ = conn.execute(ddl, []);
        }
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
        llm_used: bool,
        mode: &str,
        style: &str,
    ) -> Result<i64> {
        let ts = Local::now().format("%Y-%m-%dT%H:%M:%S").to_string();
        let words = final_text.split_whitespace().count() as i64;
        self.conn.execute(
            "INSERT INTO transcripts (ts, raw, final_text, words, audio_ms, asr_ms, llm_ms, inject_ms, total_ms, asr_engine, app, llm_used, mode, style)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                ts,
                raw,
                final_text,
                words,
                audio_ms,
                asr_ms,
                llm_ms,
                inject_ms,
                total_ms,
                asr_engine,
                app,
                if llm_used { 1i64 } else { 0i64 },
                mode,
                style
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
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

    pub fn detailed_stats(&self) -> DetailedStats {
        let mut s = DetailedStats::default();
        if let Ok((cnt, words, avg_tot, avg_asr, avg_llm, avg_inj, tot_audio_ms, llm_cnt, tr_cnt)) =
            self.conn.query_row(
                "SELECT COUNT(*),
                        COALESCE(SUM(words), 0),
                        COALESCE(AVG(total_ms), 0.0),
                        COALESCE(AVG(asr_ms), 0.0),
                        COALESCE(AVG(llm_ms), 0.0),
                        COALESCE(AVG(inject_ms), 0.0),
                        COALESCE(SUM(audio_ms), 0.0),
                        COALESCE(SUM(CASE WHEN llm_used != 0 OR llm_ms > 0.5 THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN mode = 'transform' THEN 1 ELSE 0 END), 0)
                 FROM transcripts",
                [],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, f64>(2)?,
                        r.get::<_, f64>(3)?,
                        r.get::<_, f64>(4)?,
                        r.get::<_, f64>(5)?,
                        r.get::<_, f64>(6)?,
                        r.get::<_, i64>(7)?,
                        r.get::<_, i64>(8)?,
                    ))
                },
            )
        {
            s.sessions = cnt;
            s.total_words = words;
            s.avg_latency_ms = avg_tot;
            s.avg_asr_ms = avg_asr;
            s.avg_llm_ms = avg_llm;
            s.avg_inject_ms = avg_inj;
            s.total_audio_min = tot_audio_ms / 60_000.0;
            if s.total_audio_min > 0.01 {
                s.avg_wpm = (words as f64) / s.total_audio_min;
            }
            // Time saved vs 45 WPM average keyboard typing speed
            let typing_min = (words as f64) / 45.0;
            s.time_saved_min = (typing_min - s.total_audio_min).max(0.0);
            if cnt > 0 {
                s.llm_used_pct = (llm_cnt as f64) * 100.0 / (cnt as f64);
            }
            s.transforms = tr_cnt;
        }

        // Compute p50 / p95 over last 500 dictations
        if let Ok(mut stmt) = self
            .conn
            .prepare("SELECT total_ms FROM transcripts ORDER BY id DESC LIMIT 500")
        {
            let mut vals: Vec<f64> = stmt
                .query_map([], |r| r.get::<_, f64>(0))
                .ok()
                .map(|it| it.filter_map(|v| v.ok()).collect())
                .unwrap_or_default();
            if !vals.is_empty() {
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let p = |q: f64| -> f64 {
                    let idx = ((vals.len() as f64 - 1.0) * q).round() as usize;
                    vals[idx.min(vals.len() - 1)]
                };
                s.p50_latency_ms = p(0.50);
                s.p95_latency_ms = p(0.95);
            }
        }

        // Daily words & sessions for last 14 days + streak calculation
        let today = Local::now().date_naive();
        let today_str = today.format("%Y-%m-%d").to_string();
        let cutoff_14 = (today - ChronoDuration::days(13))
            .format("%Y-%m-%d")
            .to_string();

        let mut day_map: HashMap<String, (i64, i64)> = HashMap::new();
        if let Ok(mut stmt) = self.conn.prepare(
            "SELECT substr(ts, 1, 10) AS d, COALESCE(SUM(words), 0), COUNT(*)
             FROM transcripts
             WHERE substr(ts, 1, 10) >= ?1
             GROUP BY d",
        ) {
            if let Ok(rows) = stmt.query_map(params![cutoff_14], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            }) {
                for row in rows.flatten() {
                    day_map.insert(row.0, (row.1, row.2));
                }
            }
        }

        let mut daily = Vec::with_capacity(14);
        let mut words_7d = 0i64;
        for offset in (0..14).rev() {
            let d = today - ChronoDuration::days(offset);
            let key = d.format("%Y-%m-%d").to_string();
            let label = d.format("%b %d").to_string();
            let (w, c) = day_map.get(&key).copied().unwrap_or((0, 0));
            if offset < 7 {
                words_7d += w;
            }
            if key == today_str {
                s.words_today = w;
            }
            daily.push(DailyWords {
                date: key,
                label,
                words: w,
                sessions: c,
            });
        }
        s.words_7d = words_7d;
        s.daily = daily;

        // Consecutive active-day streak (ending today or yesterday)
        let mut active_days: Vec<String> = Vec::new();
        if let Ok(mut stmt) = self.conn.prepare(
            "SELECT DISTINCT substr(ts, 1, 10) AS d FROM transcripts ORDER BY d DESC LIMIT 365",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                active_days = rows.flatten().collect();
            }
        }
        let mut streak = 0i64;
        let mut check_day = today;
        let active_set: std::collections::HashSet<&str> =
            active_days.iter().map(|x| x.as_str()).collect();
        if !active_set.contains(check_day.format("%Y-%m-%d").to_string().as_str()) {
            check_day -= ChronoDuration::days(1);
        }
        while active_set.contains(check_day.format("%Y-%m-%d").to_string().as_str()) {
            streak += 1;
            check_day -= ChronoDuration::days(1);
        }
        s.streak_days = streak;

        // Top 6 apps by word count
        if let Ok(mut stmt) = self.conn.prepare(
            "SELECT CASE WHEN trim(app) = '' THEN 'Unknown' ELSE app END AS a,
                    COUNT(*),
                    COALESCE(SUM(words), 0),
                    COALESCE(AVG(total_ms), 0.0)
             FROM transcripts
             GROUP BY a
             ORDER BY SUM(words) DESC
             LIMIT 6",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok(AppStat {
                    app: r.get(0)?,
                    sessions: r.get(1)?,
                    words: r.get(2)?,
                    avg_ms: r.get(3)?,
                })
            }) {
                s.top_apps = rows.flatten().collect();
            }
        }

        s
    }

    pub fn list_recent(&self, query: &str, app_filter: &str, limit: usize) -> Vec<TranscriptEntry> {
        let q = query.trim();
        let af = app_filter.trim();
        let lim = limit.clamp(1, 500) as i64;
        let like_q = format!("%{q}%");

        let sql = match (!q.is_empty(), !af.is_empty()) {
            (false, false) => {
                "SELECT id, ts, raw, final_text, words, audio_ms, asr_ms, llm_ms, inject_ms, total_ms, asr_engine, app, llm_used, mode, style
                 FROM transcripts ORDER BY id DESC LIMIT ?1"
            }
            (true, false) => {
                "SELECT id, ts, raw, final_text, words, audio_ms, asr_ms, llm_ms, inject_ms, total_ms, asr_engine, app, llm_used, mode, style
                 FROM transcripts
                 WHERE final_text LIKE ?1 OR raw LIKE ?1 OR app LIKE ?1
                 ORDER BY id DESC LIMIT ?2"
            }
            (false, true) => {
                "SELECT id, ts, raw, final_text, words, audio_ms, asr_ms, llm_ms, inject_ms, total_ms, asr_engine, app, llm_used, mode, style
                 FROM transcripts
                 WHERE app = ?1
                 ORDER BY id DESC LIMIT ?2"
            }
            (true, true) => {
                "SELECT id, ts, raw, final_text, words, audio_ms, asr_ms, llm_ms, inject_ms, total_ms, asr_engine, app, llm_used, mode, style
                 FROM transcripts
                 WHERE app = ?1 AND (final_text LIKE ?2 OR raw LIKE ?2)
                 ORDER BY id DESC LIMIT ?3"
            }
        };

        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<TranscriptEntry> {
            let words: i64 = r.get(4)?;
            let audio_ms: f64 = r.get(5)?;
            let llm_ms: f64 = r.get(7)?;
            let llm_used_i: i64 = r.get(12)?;
            let wpm = if audio_ms > 250.0 {
                (words as f64) / (audio_ms / 60_000.0)
            } else {
                0.0
            };
            Ok(TranscriptEntry {
                id: r.get(0)?,
                ts: r.get(1)?,
                raw: r.get(2)?,
                final_text: r.get(3)?,
                words,
                audio_ms,
                asr_ms: r.get(6)?,
                llm_ms,
                inject_ms: r.get(8)?,
                total_ms: r.get(9)?,
                asr_engine: r.get(10)?,
                app: r.get(11)?,
                llm_used: llm_used_i != 0 || llm_ms > 0.5,
                mode: r.get(13)?,
                style: r.get(14)?,
                wpm,
            })
        };

        let Ok(mut stmt) = self.conn.prepare(sql) else {
            return vec![];
        };
        let rows_res = match (!q.is_empty(), !af.is_empty()) {
            (false, false) => stmt.query_map(params![lim], map_row),
            (true, false) => stmt.query_map(params![like_q, lim], map_row),
            (false, true) => stmt.query_map(params![af, lim], map_row),
            (true, true) => stmt.query_map(params![af, like_q, lim], map_row),
        };
        rows_res
            .ok()
            .map(|it| it.flatten().collect())
            .unwrap_or_default()
    }

    pub fn delete_entry(&self, id: i64) -> Result<()> {
        self.conn
            .execute("DELETE FROM transcripts WHERE id = ?1", params![id])?;
        Ok(())
    }

    pub fn clear_all(&self) -> Result<()> {
        self.conn.execute("DELETE FROM transcripts", [])?;
        Ok(())
    }

    pub fn export_json(&self, path: &Path) -> Result<usize> {
        let entries = self.list_recent("", "", 500);
        let n = entries.len();
        let json = serde_json::to_string_pretty(&entries)?;
        std::fs::write(path, json)?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_history_analytics_search_and_delete() {
        let tmp = std::env::temp_dir().join(format!("cadent_test_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let h = History::open(&tmp).unwrap();
        let id1 = h
            .record(
                "um ship the build",
                "Ship the build.",
                2000.0,
                10.0,
                25.0,
                1.0,
                36.0,
                "nemotron-ane",
                "Cursor",
                true,
                "dictation",
                "formal",
            )
            .unwrap();
        let _id2 = h
            .record(
                "make this shorter",
                "Done.",
                1500.0,
                8.0,
                40.0,
                1.0,
                49.0,
                "nemotron-ane",
                "Slack",
                true,
                "transform",
                "casual",
            )
            .unwrap();

        let d = h.detailed_stats();
        assert_eq!(d.sessions, 2);
        assert_eq!(d.total_words, 4);
        assert_eq!(d.transforms, 1);
        assert_eq!(d.streak_days, 1);
        assert_eq!(d.daily.len(), 14);
        assert_eq!(d.top_apps.len(), 2);

        let found = h.list_recent("build", "", 50);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, id1);

        h.delete_entry(id1).unwrap();
        assert_eq!(h.stats().sessions, 1);

        let _ = std::fs::remove_file(&tmp);
    }
}
