use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use futures_core::Stream;
use mewmal_core::{BoxEventStream, EngineEvent, EventEnvelope, SessionId, ports::SessionObserver};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

pub(crate) struct EventHub {
    next_seq: u64,
    capacity: usize,
    buffer: VecDeque<EventEnvelope>,
    subscribers: Vec<mpsc::UnboundedSender<EventEnvelope>>,
    observer_tx: Option<mpsc::UnboundedSender<EventEnvelope>>,
    closed: bool,
}

impl EventHub {
    pub(crate) fn new(
        capacity: usize,
        observers: Vec<Arc<dyn SessionObserver>>,
    ) -> (Self, Option<JoinHandle<()>>) {
        let capacity = capacity.max(1);
        let (observer_tx, observer_task) = if observers.is_empty() {
            (None, None)
        } else {
            let (tx, mut rx) = mpsc::unbounded_channel::<EventEnvelope>();
            let handle = tokio::spawn(async move {
                while let Some(envelope) = rx.recv().await {
                    for observer in &observers {
                        observer.on_event(&envelope).await;
                    }
                }
            });
            (Some(tx), Some(handle))
        };

        let hub = Self {
            next_seq: 1,
            capacity,
            buffer: VecDeque::with_capacity(capacity.min(1_024)),
            subscribers: Vec::new(),
            observer_tx,
            closed: false,
        };
        (hub, observer_task)
    }

    pub(crate) fn emit(
        &mut self,
        session_id: Option<SessionId>,
        timestamp_ms: u64,
        event: EngineEvent,
    ) -> EventEnvelope {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let envelope = EventEnvelope {
            seq,
            timestamp_ms,
            session_id,
            event,
        };
        if self.buffer.len() == self.capacity {
            self.buffer.pop_front();
        }
        self.buffer.push_back(envelope.clone());
        self.subscribers
            .retain(|tx| tx.send(envelope.clone()).is_ok());
        if let Some(tx) = &self.observer_tx {
            let _ = tx.send(envelope.clone());
        }
        envelope
    }

    pub(crate) fn subscribe(&mut self, after_seq: Option<u64>) -> BoxEventStream {
        let cutoff = after_seq.unwrap_or(0);
        let replay: VecDeque<EventEnvelope> = self
            .buffer
            .iter()
            .filter(|envelope| envelope.seq > cutoff)
            .cloned()
            .collect();
        let last_emitted_seq = replay.back().map(|envelope| envelope.seq).unwrap_or(cutoff);
        let (tx, rx) = mpsc::unbounded_channel();
        if !self.closed {
            self.subscribers.push(tx);
        }

        Box::pin(EventStream {
            replay,
            live: rx,
            last_emitted_seq,
        })
    }

    pub(crate) fn current_seq(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }

    pub(crate) fn close_channels(&mut self) {
        self.closed = true;
        self.subscribers.clear();
        self.observer_tx = None;
    }
}

struct EventStream {
    replay: VecDeque<EventEnvelope>,
    live: mpsc::UnboundedReceiver<EventEnvelope>,
    last_emitted_seq: u64,
}

impl Stream for EventStream {
    type Item = EventEnvelope;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        if let Some(envelope) = this.replay.pop_front() {
            this.last_emitted_seq = this.last_emitted_seq.max(envelope.seq);
            return Poll::Ready(Some(envelope));
        }
        loop {
            match this.live.poll_recv(cx) {
                Poll::Ready(Some(envelope)) => {
                    if envelope.seq <= this.last_emitted_seq {
                        continue;
                    }
                    this.last_emitted_seq = envelope.seq;
                    return Poll::Ready(Some(envelope));
                }
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}
