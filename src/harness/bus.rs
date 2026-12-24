//! CozyEvent Bus: ordered broadcast with replay after reconnection.
//! In-memory tokio broadcast plus a per-session replay ring so a client that
//! reconnects with `Last-Event-ID` can catch up (brief section 12).

use super::core::HarnessEvent;
use std::collections::VecDeque;
use tokio::sync::broadcast;

const REPLAY_CAPACITY: usize = 512;

pub struct EventBus {
    tx: broadcast::Sender<HarnessEvent>,
    replay: VecDeque<HarnessEvent>,
    seq: u64,
    session_id: String,
}

impl EventBus {
    pub fn new(session_id: &str) -> Self {
        let (tx, _) = broadcast::channel(256);
        Self {
            tx,
            replay: VecDeque::with_capacity(REPLAY_CAPACITY),
            seq: 0,
            session_id: session_id.to_string(),
        }
    }

    pub fn next_event(&self, kind: super::core::EventKind) -> HarnessEvent {
        HarnessEvent::new(&self.session_id, self.seq + 1, kind)
    }

    /// Publish an event after its journal append succeeds.
    pub fn commit(&mut self, event: HarnessEvent) {
        debug_assert_eq!(event.seq, self.seq + 1);
        self.seq = event.seq;
        if self.replay.len() == REPLAY_CAPACITY {
            self.replay.pop_front();
        }
        self.replay.push_back(event.clone());
        let _ = self.tx.send(event);
    }

    #[cfg(test)]
    fn publish(&mut self, kind: super::core::EventKind) -> HarnessEvent {
        let event = self.next_event(kind);
        self.commit(event.clone());
        event
    }

    /// Subscribe to live events.
    pub fn subscribe(&self) -> broadcast::Receiver<HarnessEvent> {
        self.tx.subscribe()
    }

    /// Events with `seq > after` from the replay ring. Events older than the
    /// ring report the oldest retained sequence so the client can detect the
    /// gap and resynchronize instead of silently missing work.
    pub fn replay_after(&self, after: u64) -> (Vec<HarnessEvent>, bool) {
        let complete = self
            .replay
            .front()
            .map(|e| e.seq.saturating_sub(1) <= after)
            .unwrap_or(true);
        let events = self
            .replay
            .iter()
            .filter(|e| e.seq > after)
            .cloned()
            .collect();
        (events, complete)
    }

    pub fn last_seq(&self) -> u64 {
        self.seq
    }
}

#[cfg(test)]
mod tests {
    use super::super::core::EventKind;
    use super::*;

    #[test]
    fn sequences_are_monotonic() {
        let mut bus = EventBus::new("s");
        let a = bus.publish(EventKind::SessionStarted);
        let b = bus.publish(EventKind::TaskUpdated {
            state: "run".into(),
        });
        assert_eq!(b.seq, a.seq + 1);
        assert_eq!(bus.last_seq(), 2);
    }

    #[test]
    fn live_subscribers_receive_events() {
        let mut bus = EventBus::new("s");
        let mut rx = bus.subscribe();
        bus.publish(EventKind::SessionStarted);
        let got = rx.try_recv().unwrap();
        assert_eq!(got.seq, 1);
    }

    #[test]
    fn replay_returns_events_after_marker() {
        let mut bus = EventBus::new("s");
        for i in 0..5 {
            bus.publish(EventKind::TaskUpdated {
                state: format!("{i}"),
            });
        }
        let (events, complete) = bus.replay_after(3);
        assert!(complete);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].seq, 4);
    }

    #[test]
    fn replay_detects_ring_gap() {
        let mut bus = EventBus::new("s");
        for i in 0..(REPLAY_CAPACITY + 32) {
            bus.publish(EventKind::TaskUpdated {
                state: format!("{i}"),
            });
        }
        let (events, complete) = bus.replay_after(0);
        assert!(!complete, "oldest events were evicted; client must resync");
        assert_eq!(events.len(), REPLAY_CAPACITY);
    }

    #[test]
    fn replay_capacity_is_bounded() {
        let mut bus = EventBus::new("s");
        for i in 0..(REPLAY_CAPACITY + 100) {
            bus.publish(EventKind::TaskUpdated {
                state: format!("{i}"),
            });
        }
        assert!(bus.replay.len() <= REPLAY_CAPACITY);
    }
}
