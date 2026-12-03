use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, Weak};

use mewmal_core::{EngineError, ErrorCode, Result, ports::ResourceLock};
use tokio::sync::OwnedMutexGuard;
use tokio_util::sync::CancellationToken;

use crate::race_cancel;

#[derive(Default)]
pub(crate) struct ResourceLockTable {
    entries: Mutex<HashMap<ResourceLock, Weak<tokio::sync::Mutex<()>>>>,
}

impl ResourceLockTable {
    pub(crate) async fn acquire_all(
        &self,
        locks: &[ResourceLock],
        cancel: &CancellationToken,
    ) -> Result<Vec<OwnedMutexGuard<()>>> {
        if locks.is_empty() {
            return Ok(Vec::new());
        }

        let ordered: BTreeSet<&ResourceLock> = locks.iter().collect();
        let mutexes: Vec<Arc<tokio::sync::Mutex<()>>> = {
            let mut entries = self.entries.lock().unwrap_or_else(|err| err.into_inner());
            entries.retain(|_, weak| weak.strong_count() > 0);
            ordered
                .into_iter()
                .map(|key| {
                    if let Some(existing) = entries.get(key).and_then(Weak::upgrade) {
                        existing
                    } else {
                        let created = Arc::new(tokio::sync::Mutex::new(()));
                        entries.insert(key.clone(), Arc::downgrade(&created));
                        created
                    }
                })
                .collect()
        };

        let mut guards = Vec::with_capacity(mutexes.len());
        for mutex in mutexes {
            let guard = race_cancel(cancel, mutex.lock_owned())
                .await
                .ok_or_else(|| {
                    EngineError::new(ErrorCode::Cancelled, "resource lock acquisition cancelled")
                })?;
            guards.push(guard);
        }
        Ok(guards)
    }
}
