use std::future::Future;
use std::pin::pin;
use std::task::Poll;

use tokio_util::sync::CancellationToken;

mod auth;
pub mod config;
pub mod engine;
mod events;
mod history;
mod interaction;
mod locks;
mod projection;
mod session;
mod tools;

pub use config::{
    Clock, ConnectionProfile, DEFAULT_MAX_SUMMARY_TOKENS, EngineConfig, ManualApprovalPolicy,
    NoopExecutionEnvironment, RetryPolicy, SystemClock,
};
pub use engine::{DefaultEngine, EngineBuilder};

pub(crate) async fn race_cancel<F: Future>(
    cancel: &CancellationToken,
    future: F,
) -> Option<F::Output> {
    if cancel.is_cancelled() {
        return None;
    }
    let mut cancelled = pin!(cancel.cancelled());
    let mut future = pin!(future);
    std::future::poll_fn(|cx| {
        if cancelled.as_mut().poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        match future.as_mut().poll(cx) {
            Poll::Ready(output) => Poll::Ready(Some(output)),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}
