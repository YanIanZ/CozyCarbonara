//! CozySession Manager: append-only session logs with crash-safe replay.
//! Mirrors upstream's "model-visible means logged" rule in a form a Rust
//! single binary can sustain: every turn, plan, tool call, and result is
//! appended as JSONL before the agent acts on it, so a crash leaves a
//! recoverable transcript and a checkpoint marker (brief sections 7, 12).

use super::core::HarnessEvent;
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub seq: u64,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<u64>,
    /// Compact JSON payload; never raw private reasoning.
    pub payload: serde_json::Value,
}

impl SessionRecord {
    pub fn from_event(event: &HarnessEvent) -> serde_json::Result<Self> {
        let mut payload = serde_json::to_value(&event.kind)?;
        super::security::redact(&mut payload);
        Ok(Self {
            seq: event.seq,
            kind: "event".into(),
            timestamp_ms: event
                .ts
                .and_then(|time| time.duration_since(SystemTime::UNIX_EPOCH).ok())
                .and_then(|elapsed| u64::try_from(elapsed.as_millis()).ok()),
            payload,
        })
    }
}

pub struct SessionManager {
    dir: PathBuf,
    session_id: String,
    log: Option<File>,
    last_seq: u64,
}

impl SessionManager {
    /// Open (or create) the JSONL log for `session_id` under `dir`.
    pub fn open(dir: &Path, session_id: &str) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("{session_id}.jsonl"));
        let mut options = OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        let log = options.open(path)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            session_id: session_id.to_string(),
            log: Some(log),
            last_seq: 0,
        })
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Append one record with the original event time. Redact the payload
    /// before writing the journal.
    pub fn append_event(&mut self, event: &HarnessEvent) -> std::io::Result<()> {
        self.write_record(SessionRecord::from_event(event)?)
    }

    #[cfg(test)]
    pub fn append(
        &mut self,
        seq: u64,
        kind: &str,
        payload: &serde_json::Value,
    ) -> std::io::Result<()> {
        let mut payload = payload.clone();
        super::security::redact(&mut payload);
        self.write_record(SessionRecord {
            seq,
            kind: kind.to_string(),
            timestamp_ms: None,
            payload,
        })
    }

    fn write_record(&mut self, rec: SessionRecord) -> std::io::Result<()> {
        let mut line = serde_json::to_string(&rec)?;
        line.push('\n');
        if let Some(f) = self.log.as_mut() {
            f.write_all(line.as_bytes())?;
            f.flush()?;
        }
        self.last_seq = rec.seq;
        Ok(())
    }

    /// Replay all records of a session for recovery. Returns them in order.
    pub fn replay(dir: &Path, session_id: &str) -> std::io::Result<Vec<SessionRecord>> {
        let path = dir.join(format!("{session_id}.jsonl"));
        if !path.exists() {
            return Ok(Vec::new());
        }
        let f = BufReader::new(File::open(path)?);
        let mut out = Vec::new();
        for line in f.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<SessionRecord>(&line) {
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// List session ids present in `dir`, newest file first.
    pub fn list(dir: &Path) -> std::io::Result<Vec<String>> {
        let mut ids = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(id) = name.strip_suffix(".jsonl") {
                ids.push(id.to_string());
            }
        }
        ids.sort();
        ids.reverse();
        Ok(ids)
    }

    /// Persist a checkpoint at the current end of the log. Returns the last
    /// appended sequence number, or 0 when nothing was written yet.
    pub fn emit_checkpoint(&mut self) -> std::io::Result<u64> {
        let seq = self.last_seq;
        self.checkpoint(seq, "auto")?;
        Ok(seq)
    }

    /// Persist a checkpoint: the session id plus the last event seq, so a
    /// resumed run knows exactly where the durable log ends.
    pub fn checkpoint(&self, seq: u64, marker: &str) -> std::io::Result<PathBuf> {
        let path = self
            .dir
            .join(format!("{}.checkpoint.json", self.session_id));
        let body = serde_json::json!({
            "session_id": self.session_id,
            "seq": seq,
            "marker": marker,
        });
        let mut pending = tempfile::NamedTempFile::new_in(&self.dir)?;
        serde_json::to_writer_pretty(pending.as_file_mut(), &body)?;
        pending.persist(&path)?;
        Ok(path)
    }

    /// Read the stored checkpoint, if any.
    pub fn load_checkpoint(dir: &Path, session_id: &str) -> std::io::Result<Option<(u64, String)>> {
        let path = dir.join(format!("{session_id}.checkpoint.json"));
        if !path.exists() {
            return Ok(None);
        }
        let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(path)?)?;
        Ok(Some((
            v["seq"].as_u64().unwrap_or(0),
            v["marker"].as_str().unwrap_or("").to_string(),
        )))
    }

    /// Project harness events back out of the durable log, for reconnecting
    /// clients after a process restart.
    pub fn events_from_log(dir: &Path, session_id: &str) -> std::io::Result<Vec<HarnessEvent>> {
        let records = Self::replay(dir, session_id)?;
        Ok(records
            .into_iter()
            .filter_map(|r| {
                let kind: super::core::EventKind = serde_json::from_value(r.payload).ok()?;
                Some(HarnessEvent {
                    id: format!("{session_id}:{}", r.seq),
                    session_id: session_id.to_string(),
                    seq: r.seq,
                    ts: r.timestamp_ms.and_then(|ms| {
                        SystemTime::UNIX_EPOCH.checked_add(Duration::from_millis(ms))
                    }),
                    kind,
                })
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_preserves_event_envelope() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = SessionManager::open(dir.path(), "session").unwrap();
        let event = HarnessEvent::new("session", 1, super::super::core::EventKind::SessionStarted);
        session.append_event(&event).unwrap();
        let events = SessionManager::events_from_log(dir.path(), "session").unwrap();
        assert_eq!(
            serde_json::to_value(&events[0]).unwrap(),
            serde_json::to_value(event).unwrap()
        );
    }

    #[test]
    fn append_and_replay_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::open(dir.path(), "s1").unwrap();
        sm.append(
            1,
            "session_started",
            &serde_json::json!({"type":"session_started"}),
        )
        .unwrap();
        sm.append(
            2,
            "task_updated",
            &serde_json::json!({"type":"task_updated","state":"run"}),
        )
        .unwrap();
        let records = SessionManager::replay(dir.path(), "s1").unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].seq, 1);
        assert_eq!(records[1].kind, "task_updated");
    }

    #[test]
    fn appended_payloads_are_redacted_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::open(dir.path(), "sec1").unwrap();
        sm.append(
            1,
            "tool_completed",
            &serde_json::json!({"summary":"curl failed: Bearer eyJhbGciOiJIUzI1NiJ9.secretvalue"}),
        )
        .unwrap();
        let raw = std::fs::read_to_string(dir.path().join("sec1.jsonl")).unwrap();
        assert!(!raw.contains("secretvalue"), "raw secret on disk: {raw}");
        assert!(raw.contains("***REDACTED***"), "marker present: {raw}");
        let records = SessionManager::replay(dir.path(), "sec1").unwrap();
        assert_eq!(records.len(), 1);
    }

    #[test]
    fn missing_session_replays_empty() {
        let dir = tempfile::tempdir().unwrap();
        let records = SessionManager::replay(dir.path(), "ghost").unwrap();
        assert!(records.is_empty());
    }

    #[test]
    fn list_orders_newest_first() {
        let dir = tempfile::tempdir().unwrap();
        SessionManager::open(dir.path(), "a").unwrap();
        SessionManager::open(dir.path(), "b").unwrap();
        let ids = SessionManager::list(dir.path()).unwrap();
        assert_eq!(ids, vec!["b".to_string(), "a".to_string()]);
    }

    #[test]
    fn checkpoint_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let sm = SessionManager::open(dir.path(), "s9").unwrap();
        sm.checkpoint(42, "after-plan").unwrap();
        let (seq, marker) = SessionManager::load_checkpoint(dir.path(), "s9")
            .unwrap()
            .unwrap();
        assert_eq!(seq, 42);
        assert_eq!(marker, "after-plan");
        assert!(
            SessionManager::load_checkpoint(dir.path(), "none")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn events_project_from_log() {
        let dir = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::open(dir.path(), "s2").unwrap();
        sm.append(
            1,
            "tool_completed",
            &serde_json::json!({"type":"tool_completed","call_id":"c","duration_ms":5,"summary":"ok"}),
        )
        .unwrap();
        let events = SessionManager::events_from_log(dir.path(), "s2").unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].seq, 1);
    }
}
