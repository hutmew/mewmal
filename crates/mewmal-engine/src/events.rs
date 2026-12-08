use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};

use futures_core::Stream;
use mewmal_core::{
    BoxEventStream, EngineError, EngineEvent, ErrorCode, EventEnvelope, Result, SessionId,
    ports::SessionObserver,
};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

static NEXT_RUNTIME_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

tokio::task_local! {
    static OBSERVER_CONTEXT: (SessionId, u64);
}

pub(crate) fn next_runtime_instance_id() -> u64 {
    NEXT_RUNTIME_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn current_observer_context() -> Option<(SessionId, u64)> {
    OBSERVER_CONTEXT.try_with(|ctx| *ctx).ok()
}

async fn notify_observer_isolated(observer: &Arc<dyn SessionObserver>, envelope: &EventEnvelope) {
    let Ok(mut fut) =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer.on_event(envelope)))
    else {
        return;
    };
    let _ = std::future::poll_fn(|cx| {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fut.as_mut().poll(cx))) {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(())) | Err(_) => Poll::Ready(()),
        }
    })
    .await;
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(fut)));
}

async fn dispatch_to_observers(observers: &[Arc<dyn SessionObserver>], envelope: &EventEnvelope) {
    for observer in observers {
        notify_observer_isolated(observer, envelope).await;
    }
}

pub(crate) struct EventHub {
    next_seq: u64,
    capacity: usize,
    buffer: VecDeque<EventEnvelope>,
    subscribers: Vec<mpsc::Sender<EventEnvelope>>,
    observer_tx: Option<mpsc::Sender<EventEnvelope>>,
    global_observers: Vec<Arc<dyn SessionObserver>>,
    is_global: bool,
    closed: bool,
}

impl EventHub {
    pub(crate) fn new(
        session_id: SessionId,
        instance_id: u64,
        capacity: usize,
        observers: Vec<Arc<dyn SessionObserver>>,
    ) -> (Self, Option<JoinHandle<()>>) {
        let capacity = capacity.max(1);
        let (observer_tx, observer_task) = if observers.is_empty() {
            (None, None)
        } else {
            let (tx, mut rx) = mpsc::channel::<EventEnvelope>(capacity);
            let handle = tokio::spawn(OBSERVER_CONTEXT.scope(
                (session_id, instance_id),
                async move {
                    while let Some(envelope) = rx.recv().await {
                        dispatch_to_observers(&observers, &envelope).await;
                    }
                },
            ));
            (Some(tx), Some(handle))
        };

        let hub = Self {
            next_seq: 1,
            capacity,
            buffer: VecDeque::with_capacity(capacity.min(1_024)),
            subscribers: Vec::new(),
            observer_tx,
            global_observers: Vec::new(),
            is_global: false,
            closed: false,
        };
        (hub, observer_task)
    }

    pub(crate) fn new_global(capacity: usize, observers: Vec<Arc<dyn SessionObserver>>) -> Self {
        let capacity = capacity.max(1);
        Self {
            next_seq: 1,
            capacity,
            buffer: VecDeque::with_capacity(capacity.min(1_024)),
            subscribers: Vec::new(),
            observer_tx: None,
            global_observers: observers,
            is_global: true,
            closed: false,
        }
    }

    pub(crate) fn emit(
        &mut self,
        session_id: Option<SessionId>,
        timestamp_ms: u64,
        event: EngineEvent,
    ) -> EventEnvelope {
        if !self.closed
            && !self.global_observers.is_empty()
            && self
                .observer_tx
                .as_ref()
                .is_none_or(mpsc::Sender::is_closed)
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let observers = self.global_observers.clone();
            let (tx, mut rx) = mpsc::channel::<EventEnvelope>(self.capacity);
            handle.spawn(async move {
                while let Some(envelope) = rx.recv().await {
                    dispatch_to_observers(&observers, &envelope).await;
                }
            });
            self.observer_tx = Some(tx);
        }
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
            .retain(|tx| tx.try_send(envelope.clone()).is_ok());
        if let Some(tx) = &self.observer_tx {
            let _ = tx.try_send(envelope.clone());
        }
        envelope
    }

    pub(crate) fn subscribe(&mut self, after_seq: Option<u64>) -> Result<BoxEventStream> {
        let current_seq = self.current_seq();
        if let Some(cursor) = after_seq {
            if cursor > current_seq {
                let message = if self.is_global {
                    "event cursor is ahead of current engine sequence; subscribe from the latest sequence"
                } else {
                    "event cursor is ahead of current session sequence; fetch a fresh snapshot"
                };
                return Err(EngineError::new(ErrorCode::InvalidState, message)
                    .with_detail("after_seq", cursor)
                    .with_detail("current_seq", current_seq));
            }
            if let Some(first) = self.buffer.front()
                && cursor.saturating_add(1) < first.seq
            {
                let message = if self.is_global {
                    "event cursor predates retained engine replay buffer; subscribe without after_seq"
                } else {
                    "event cursor predates retained replay buffer; fetch a fresh snapshot"
                };
                return Err(EngineError::new(ErrorCode::InvalidState, message)
                    .with_detail("after_seq", cursor)
                    .with_detail("earliest_seq", first.seq)
                    .with_detail("current_seq", current_seq));
            }
        }

        let cutoff = after_seq.unwrap_or(0);
        let replay: VecDeque<EventEnvelope> = self
            .buffer
            .iter()
            .filter(|envelope| envelope.seq > cutoff)
            .cloned()
            .collect();
        let last_emitted_seq = replay.back().map(|envelope| envelope.seq).unwrap_or(cutoff);
        let (tx, rx) = mpsc::channel(self.capacity);
        if !self.closed {
            self.subscribers.retain(|existing| !existing.is_closed());
            self.subscribers.push(tx);
        }

        Ok(Box::pin(EventStream {
            replay,
            live: rx,
            last_emitted_seq,
        }))
    }

    pub(crate) fn current_seq(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }

    pub(crate) fn close_channels(&mut self) {
        self.closed = true;
        self.subscribers.clear();
        self.observer_tx = None;
        self.global_observers.clear();
    }
}

struct EventStream {
    replay: VecDeque<EventEnvelope>,
    live: mpsc::Receiver<EventEnvelope>,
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

#[cfg(test)]
mod tests {
    use mewmal_core::TurnId;

    use super::*;

    #[test]
    fn lagged_subscriber_disconnects_cleanly_without_unbounded_growth() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_time()
            .build()
            .unwrap();
        rt.block_on(async {
            let session_id = SessionId::new();
            let (mut hub, _) = EventHub::new(session_id, 1, 2, Vec::new());
            let mut stream = hub.subscribe(None).unwrap();

            for i in 0..5 {
                hub.emit(
                    Some(session_id),
                    i,
                    EngineEvent::TurnStarted {
                        turn_id: TurnId::new(),
                    },
                );
            }

            let mut received = Vec::new();
            while let Some(envelope) =
                std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await
            {
                received.push(envelope.seq);
            }
            assert_eq!(received, vec![1, 2]);
        });
    }

    #[test]
    fn subscribe_rejects_cursors_ahead_of_seq_or_evicted_from_buffer() {
        let session_id = SessionId::new();
        let (mut hub, _) = EventHub::new(session_id, 1, 2, Vec::new());

        assert!(hub.subscribe(Some(0)).is_ok());
        assert_eq!(
            hub.subscribe(Some(1)).err().unwrap().code,
            ErrorCode::InvalidState
        );

        for i in 1..=4 {
            hub.emit(
                Some(session_id),
                i,
                EngineEvent::TurnStarted {
                    turn_id: TurnId::new(),
                },
            );
        }

        assert_eq!(
            hub.subscribe(Some(1)).err().unwrap().code,
            ErrorCode::InvalidState
        );
        assert_eq!(
            hub.subscribe(Some(5)).err().unwrap().code,
            ErrorCode::InvalidState
        );
        assert!(hub.subscribe(Some(2)).is_ok());
        assert!(hub.subscribe(Some(4)).is_ok());
    }

    #[test]
    fn subscribe_prunes_closed_subscribers_without_emitting() {
        let mut hub = EventHub::new_global(8, Vec::new());
        for _ in 0..16 {
            let stream = hub.subscribe(None).unwrap();
            drop(stream);
        }
        let active = hub.subscribe(None).unwrap();
        assert_eq!(hub.subscribers.len(), 1);
        drop(active);
    }

    #[test]
    fn panicking_observer_does_not_drop_sibling_or_subsequent_events() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use async_trait::async_trait;

        struct AlwaysPanicObserver {
            calls: AtomicUsize,
        }

        #[async_trait]
        impl SessionObserver for AlwaysPanicObserver {
            fn name(&self) -> &str {
                "always-panic"
            }

            async fn on_event(&self, envelope: &EventEnvelope) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                panic!("observer boom at seq {}", envelope.seq);
            }
        }

        struct PendingThenPollAndDropPanicFuture {
            yielded: bool,
            panic_on_poll: bool,
        }

        impl std::future::Future for PendingThenPollAndDropPanicFuture {
            type Output = ();

            fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                if !self.yielded {
                    self.yielded = true;
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
                if self.panic_on_poll {
                    panic!("poll panic after pending");
                }
                Poll::Ready(())
            }
        }

        impl Drop for PendingThenPollAndDropPanicFuture {
            fn drop(&mut self) {
                if !std::thread::panicking() {
                    panic!("drop panic");
                }
            }
        }

        struct PendingPanicObserver {
            panic_on_poll: bool,
        }

        impl SessionObserver for PendingPanicObserver {
            fn name(&self) -> &str {
                if self.panic_on_poll {
                    "pending-poll-panic"
                } else {
                    "pending-drop-panic"
                }
            }

            fn on_event<'life0, 'life1, 'async_trait>(
                &'life0 self,
                _envelope: &'life1 EventEnvelope,
            ) -> Pin<Box<dyn std::future::Future<Output = ()> + Send + 'async_trait>>
            where
                'life0: 'async_trait,
                'life1: 'async_trait,
                Self: 'async_trait,
            {
                Box::pin(PendingThenPollAndDropPanicFuture {
                    yielded: false,
                    panic_on_poll: self.panic_on_poll,
                })
            }
        }

        struct CollectingObserver {
            seen: Mutex<Vec<u64>>,
        }

        #[async_trait]
        impl SessionObserver for CollectingObserver {
            fn name(&self) -> &str {
                "collector"
            }

            async fn on_event(&self, envelope: &EventEnvelope) {
                self.seen.lock().unwrap().push(envelope.seq);
            }
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_time()
            .build()
            .unwrap();
        rt.block_on(async {
            let session_id = SessionId::new();
            let always_panic = Arc::new(AlwaysPanicObserver {
                calls: AtomicUsize::new(0),
            });
            let poll_panicker = Arc::new(PendingPanicObserver {
                panic_on_poll: true,
            });
            let drop_panicker = Arc::new(PendingPanicObserver {
                panic_on_poll: false,
            });
            let collector = Arc::new(CollectingObserver {
                seen: Mutex::new(Vec::new()),
            });
            let (mut hub, task) = EventHub::new(
                session_id,
                1,
                16,
                vec![
                    Arc::clone(&always_panic) as Arc<dyn SessionObserver>,
                    Arc::clone(&poll_panicker) as Arc<dyn SessionObserver>,
                    Arc::clone(&drop_panicker) as Arc<dyn SessionObserver>,
                    Arc::clone(&collector) as Arc<dyn SessionObserver>,
                ],
            );
            for seq in 1..=3 {
                hub.emit(
                    Some(session_id),
                    seq,
                    EngineEvent::TurnStarted {
                        turn_id: TurnId::new(),
                    },
                );
            }
            hub.close_channels();
            task.unwrap().await.unwrap();
            assert_eq!(always_panic.calls.load(Ordering::SeqCst), 3);
            assert_eq!(*collector.seen.lock().unwrap(), vec![1, 2, 3]);

            let global_always_panic = Arc::new(AlwaysPanicObserver {
                calls: AtomicUsize::new(0),
            });
            let global_poll_panicker = Arc::new(PendingPanicObserver {
                panic_on_poll: true,
            });
            let global_drop_panicker = Arc::new(PendingPanicObserver {
                panic_on_poll: false,
            });
            let global_collector = Arc::new(CollectingObserver {
                seen: Mutex::new(Vec::new()),
            });
            let mut global_hub = EventHub::new_global(
                16,
                vec![
                    Arc::clone(&global_always_panic) as Arc<dyn SessionObserver>,
                    Arc::clone(&global_poll_panicker) as Arc<dyn SessionObserver>,
                    Arc::clone(&global_drop_panicker) as Arc<dyn SessionObserver>,
                    Arc::clone(&global_collector) as Arc<dyn SessionObserver>,
                ],
            );
            for seq in 1..=3 {
                global_hub.emit(
                    None,
                    seq,
                    EngineEvent::TurnStarted {
                        turn_id: TurnId::new(),
                    },
                );
            }
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
            while global_collector.seen.lock().unwrap().len() < 3 {
                assert!(tokio::time::Instant::now() < deadline);
                tokio::task::yield_now().await;
            }
            assert_eq!(global_always_panic.calls.load(Ordering::SeqCst), 3);
            assert_eq!(*global_collector.seen.lock().unwrap(), vec![1, 2, 3]);
        });
    }
}
