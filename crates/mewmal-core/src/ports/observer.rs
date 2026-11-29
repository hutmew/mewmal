use async_trait::async_trait;

use crate::event::EventEnvelope;

#[async_trait]
pub trait SessionObserver: Send + Sync {
    fn name(&self) -> &str;

    async fn on_event(&self, envelope: &EventEnvelope);
}
