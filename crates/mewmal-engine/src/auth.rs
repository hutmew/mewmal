use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use mewmal_core::{
    AuthFlowEvent, AuthFlowStart, BoxEventStream, ConnectionId, EngineError, EngineEvent,
    ErrorCode, ProviderId, Result,
    ports::{
        Credential, CredentialStore, OAuthFlowHandle, OAuthMethod, OAuthProvider, SessionObserver,
    },
};
use tokio::sync::{oneshot, watch};
use tokio_util::sync::CancellationToken;

use crate::config::{Clock, ConnectionProfile};
use crate::events::EventHub;
use crate::race_cancel;

pub(crate) fn encode_credential_key_segment(raw: &str) -> String {
    let mut encoded = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '%' => encoded.push_str("%25"),
            ':' => encoded.push_str("%3A"),
            other => encoded.push(other),
        }
    }
    encoded
}

pub(crate) fn oauth_credential_key(provider_id: &ProviderId) -> String {
    format!(
        "oauth:{}",
        encode_credential_key_segment(provider_id.as_str())
    )
}

pub(crate) fn resolve_auth_connection_id(
    provider_id: &ProviderId,
    connections: &HashMap<ConnectionId, ConnectionProfile>,
) -> Result<ConnectionId> {
    let mut matching: Vec<&ConnectionId> = connections
        .values()
        .filter(|profile| profile.provider_id.as_ref() == Some(provider_id))
        .map(|profile| &profile.id)
        .collect();
    match matching.len() {
        0 => {
            let fallback = ConnectionId::parse(provider_id.as_str())?;
            if let Some(existing) = connections.get(&fallback) {
                let mut err = EngineError::new(
                    ErrorCode::InvalidConfiguration,
                    "fallback connection_id collides with an existing connection profile",
                )
                .with_detail("provider_id", provider_id.as_str())
                .with_detail("connection_id", fallback.as_str());
                if let Some(existing_provider_id) = &existing.provider_id {
                    err = err.with_detail("existing_provider_id", existing_provider_id.as_str());
                }
                return Err(err);
            }
            Ok(fallback)
        }
        1 => Ok(matching.pop().unwrap().clone()),
        count => {
            matching.sort_by(|a, b| a.as_str().cmp(b.as_str()));
            let candidates: Vec<&str> = matching.iter().map(|id| id.as_str()).collect();
            Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "multiple connection profiles match oauth provider",
            )
            .with_detail("provider_id", provider_id.as_str())
            .with_detail("connection_ids", candidates)
            .with_detail("match_count", count))
        }
    }
}

pub(crate) fn select_oauth_method(
    provider: &dyn OAuthProvider,
    requested: Option<OAuthMethod>,
) -> Result<OAuthMethod> {
    let supported = provider.supported_methods();
    if supported.is_empty() {
        return Err(EngineError::new(
            ErrorCode::InvalidConfiguration,
            "oauth provider declares no supported authentication methods",
        )
        .with_detail("provider_id", provider.id().as_str()));
    }
    match requested {
        Some(method) => {
            if supported.contains(&method) {
                Ok(method)
            } else {
                Err(EngineError::new(
                    ErrorCode::UnsupportedCapability,
                    "requested oauth method is not supported by provider",
                )
                .with_detail("provider_id", provider.id().as_str()))
            }
        }
        None => Ok(supported[0].clone()),
    }
}

#[derive(Default)]
struct ProviderOpLocks {
    entries: Mutex<HashMap<ProviderId, Weak<tokio::sync::Mutex<()>>>>,
}

impl ProviderOpLocks {
    async fn lock(&self, provider_id: &ProviderId) -> tokio::sync::OwnedMutexGuard<()> {
        let mutex = {
            let mut entries = self.entries.lock().unwrap_or_else(|err| err.into_inner());
            entries.retain(|_, weak| weak.strong_count() > 0);
            if let Some(existing) = entries.get(provider_id).and_then(Weak::upgrade) {
                existing
            } else {
                let created = Arc::new(tokio::sync::Mutex::new(()));
                entries.insert(provider_id.clone(), Arc::downgrade(&created));
                created
            }
        };
        mutex.lock_owned().await
    }
}

enum FlowSlot {
    Starting {
        flow_id: u64,
        cancel: CancellationToken,
        done_rx: watch::Receiver<bool>,
    },
    Running {
        flow_id: u64,
        cancel: CancellationToken,
        done_rx: watch::Receiver<bool>,
    },
    Persisting {
        flow_id: u64,
        done_rx: watch::Receiver<bool>,
    },
}

impl FlowSlot {
    fn flow_id(&self) -> u64 {
        match self {
            Self::Starting { flow_id, .. }
            | Self::Running { flow_id, .. }
            | Self::Persisting { flow_id, .. } => *flow_id,
        }
    }

    fn cancel_if_cancellable(&self) {
        match self {
            Self::Starting { cancel, .. } | Self::Running { cancel, .. } => cancel.cancel(),
            Self::Persisting { .. } => {}
        }
    }

    fn done_rx(&self) -> watch::Receiver<bool> {
        match self {
            Self::Starting { done_rx, .. }
            | Self::Running { done_rx, .. }
            | Self::Persisting { done_rx, .. } => done_rx.clone(),
        }
    }
}

#[derive(Default)]
struct AuthState {
    next_flow_id: u64,
    active_flows: HashMap<ProviderId, FlowSlot>,
}

struct AuthInner {
    providers: HashMap<ProviderId, Arc<dyn OAuthProvider>>,
    credential_store: Option<Arc<dyn CredentialStore>>,
    connections: HashMap<ConnectionId, ConnectionProfile>,
    clock: Arc<dyn Clock>,
    op_locks: ProviderOpLocks,
    state: Mutex<AuthState>,
    events: Mutex<EventHub>,
}

impl AuthInner {
    fn emit_event_at(&self, timestamp_ms: u64, event: EngineEvent) {
        let mut hub = self.events.lock().unwrap_or_else(|err| err.into_inner());
        hub.emit(None, timestamp_ms, event);
    }

    fn emit_event(&self, event: EngineEvent) {
        self.emit_event_at(self.clock.now_ms(), event);
    }

    fn remove_flow_if_matching(&self, provider_id: &ProviderId, flow_id: u64) {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        if state
            .active_flows
            .get(provider_id)
            .is_some_and(|slot| slot.flow_id() == flow_id)
        {
            state.active_flows.remove(provider_id);
        }
    }

    fn try_enter_persisting(&self, provider_id: &ProviderId, flow_id: u64) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let done_rx = match state.active_flows.get(provider_id) {
            Some(FlowSlot::Running {
                flow_id: active_id,
                cancel,
                done_rx,
            }) if *active_id == flow_id && !cancel.is_cancelled() => done_rx.clone(),
            _ => return false,
        };
        state.active_flows.insert(
            provider_id.clone(),
            FlowSlot::Persisting { flow_id, done_rx },
        );
        true
    }

    fn finish_flow_slot(&self, provider_id: &ProviderId, flow_id: u64, event: AuthFlowEvent) {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        if state
            .active_flows
            .get(provider_id)
            .is_some_and(|slot| slot.flow_id() == flow_id)
        {
            state.active_flows.remove(provider_id);
            self.emit_event(EngineEvent::AuthFlow(event));
        }
    }
}

struct StartFlowGuard {
    inner: Arc<AuthInner>,
    provider_id: ProviderId,
    flow_id: u64,
    cancel: CancellationToken,
    done_tx: Option<watch::Sender<bool>>,
}

impl StartFlowGuard {
    fn take_for_running(&mut self) -> watch::Sender<bool> {
        self.done_tx
            .take()
            .expect("start flow guard already consumed")
    }
}

impl Drop for StartFlowGuard {
    fn drop(&mut self) {
        if let Some(done_tx) = self.done_tx.take() {
            self.cancel.cancel();
            self.inner
                .remove_flow_if_matching(&self.provider_id, self.flow_id);
            let _ = done_tx.send(true);
        }
    }
}

struct FlowExitGuard {
    inner: Arc<AuthInner>,
    provider_id: ProviderId,
    flow_id: u64,
    cancel: CancellationToken,
    done_tx: Option<watch::Sender<bool>>,
}

impl FlowExitGuard {
    fn finish(mut self, event: AuthFlowEvent) {
        if let Some(done_tx) = self.done_tx.take() {
            self.inner
                .finish_flow_slot(&self.provider_id, self.flow_id, event);
            let _ = done_tx.send(true);
        }
    }
}

impl Drop for FlowExitGuard {
    fn drop(&mut self) {
        if let Some(done_tx) = self.done_tx.take() {
            self.cancel.cancel();
            self.inner.finish_flow_slot(
                &self.provider_id,
                self.flow_id,
                AuthFlowEvent::Failed {
                    provider_id: self.provider_id.clone(),
                    error: EngineError::new(
                        ErrorCode::Internal,
                        "authentication flow task terminated unexpectedly",
                    ),
                },
            );
            let _ = done_tx.send(true);
        }
    }
}

struct AuthTaskParams {
    inner: Arc<AuthInner>,
    provider_id: ProviderId,
    connection_id: ConnectionId,
    provider: Arc<dyn OAuthProvider>,
    credential_store: Arc<dyn CredentialStore>,
    handle: Box<dyn OAuthFlowHandle>,
    cancel: CancellationToken,
    exit_guard: FlowExitGuard,
}

async fn run_auth_flow_task(params: AuthTaskParams) {
    let AuthTaskParams {
        exit_guard,
        inner,
        provider_id,
        connection_id,
        provider,
        credential_store,
        cancel,
        mut handle,
    } = params;

    let completion = race_cancel(&cancel, handle.wait_for_completion(cancel.child_token())).await;
    drop(handle);
    let Some(wait_result) = completion else {
        exit_guard.finish(AuthFlowEvent::Cancelled { provider_id });
        return;
    };

    let (credentials, mut identity) = match wait_result {
        Ok(result) => result,
        Err(error) => {
            if cancel.is_cancelled() {
                exit_guard.finish(AuthFlowEvent::Cancelled { provider_id });
            } else {
                exit_guard.finish(AuthFlowEvent::Failed { provider_id, error });
            }
            return;
        }
    };

    if cancel.is_cancelled() {
        exit_guard.finish(AuthFlowEvent::Cancelled { provider_id });
        return;
    }

    if credentials.access_token.trim().is_empty() {
        exit_guard.finish(AuthFlowEvent::Failed {
            provider_id: provider_id.clone(),
            error: EngineError::new(
                ErrorCode::ProtocolError,
                "oauth provider returned blank access_token",
            )
            .with_detail("provider_id", provider_id.as_str()),
        });
        return;
    }

    if identity.is_none() {
        if cancel.is_cancelled() {
            exit_guard.finish(AuthFlowEvent::Cancelled { provider_id });
            return;
        }
        match race_cancel(
            &cancel,
            provider.fetch_identity(&credentials, cancel.child_token()),
        )
        .await
        {
            None => {
                exit_guard.finish(AuthFlowEvent::Cancelled { provider_id });
                return;
            }
            Some(Ok(fetched)) => {
                identity = fetched;
            }
            Some(Err(mut error)) => {
                if cancel.is_cancelled() {
                    exit_guard.finish(AuthFlowEvent::Cancelled { provider_id });
                    return;
                }
                if !error.details.contains_key("provider_id") {
                    error = error.with_detail("provider_id", provider_id.as_str());
                }
                inner.emit_event(EngineEvent::Warning { error });
            }
        }
    }

    if !inner.try_enter_persisting(&provider_id, exit_guard.flow_id) {
        exit_guard.finish(AuthFlowEvent::Cancelled { provider_id });
        return;
    }

    let key = oauth_credential_key(&provider_id);
    let credential = Credential::OAuth {
        credentials,
        identity,
    };
    match credential_store.set(&key, &credential).await {
        Ok(()) => {
            exit_guard.finish(AuthFlowEvent::Completed {
                provider_id,
                connection_id,
            });
        }
        Err(error) => {
            exit_guard.finish(AuthFlowEvent::Failed { provider_id, error });
        }
    }
}

pub(crate) struct AuthManager {
    inner: Arc<AuthInner>,
}

impl AuthManager {
    pub(crate) fn new(
        providers: HashMap<ProviderId, Arc<dyn OAuthProvider>>,
        credential_store: Option<Arc<dyn CredentialStore>>,
        connections: HashMap<ConnectionId, ConnectionProfile>,
        clock: Arc<dyn Clock>,
        event_buffer_capacity: usize,
        observers: Vec<Arc<dyn SessionObserver>>,
    ) -> Self {
        Self {
            inner: Arc::new(AuthInner {
                providers,
                credential_store,
                connections,
                clock,
                op_locks: ProviderOpLocks::default(),
                state: Mutex::new(AuthState::default()),
                events: Mutex::new(EventHub::new_global(event_buffer_capacity, observers)),
            }),
        }
    }

    pub(crate) fn credential_store(&self) -> Option<&Arc<dyn CredentialStore>> {
        self.inner.credential_store.as_ref()
    }

    pub(crate) fn oauth_provider(
        &self,
        provider_id: &ProviderId,
    ) -> Option<&Arc<dyn OAuthProvider>> {
        self.inner.providers.get(provider_id)
    }

    pub(crate) fn subscribe(&self, after_seq: Option<u64>) -> Result<BoxEventStream> {
        let mut hub = self
            .inner
            .events
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        hub.subscribe(after_seq)
    }

    pub(crate) async fn start_auth_flow(
        &self,
        provider_id: &ProviderId,
        method: Option<OAuthMethod>,
    ) -> Result<AuthFlowStart> {
        let Some(credential_store) = self.inner.credential_store.as_ref().map(Arc::clone) else {
            return Err(EngineError::new(
                ErrorCode::UnsupportedCapability,
                "credential store is not configured",
            ));
        };
        let Some(provider) = self.inner.providers.get(provider_id).map(Arc::clone) else {
            return Err(
                EngineError::new(ErrorCode::NotFound, "oauth provider is not registered")
                    .with_detail("provider_id", provider_id.as_str()),
            );
        };
        let selected_method = select_oauth_method(provider.as_ref(), method)?;
        let connection_id = resolve_auth_connection_id(provider_id, &self.inner.connections)?;

        let (flow_id, cancel, mut start_guard) = {
            let _op_guard = self.inner.op_locks.lock(provider_id).await;
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if state.active_flows.contains_key(provider_id) {
                return Err(EngineError::new(
                    ErrorCode::Conflict,
                    "an authentication flow is already in progress for this provider",
                )
                .with_detail("provider_id", provider_id.as_str()));
            }
            let flow_id = state.next_flow_id;
            state.next_flow_id = state.next_flow_id.saturating_add(1);
            let cancel = CancellationToken::new();
            let (done_tx, done_rx) = watch::channel(false);
            state.active_flows.insert(
                provider_id.clone(),
                FlowSlot::Starting {
                    flow_id,
                    cancel: cancel.clone(),
                    done_rx,
                },
            );
            let guard = StartFlowGuard {
                inner: Arc::clone(&self.inner),
                provider_id: provider_id.clone(),
                flow_id,
                cancel: cancel.clone(),
                done_tx: Some(done_tx),
            };
            (flow_id, cancel, guard)
        };

        let start_outcome = race_cancel(
            &cancel,
            provider.start_flow(selected_method, cancel.child_token()),
        )
        .await;

        let handle = match start_outcome {
            None => {
                return Err(EngineError::new(
                    ErrorCode::Cancelled,
                    "authentication flow cancelled",
                )
                .with_detail("provider_id", provider_id.as_str()));
            }
            Some(Ok(handle)) => handle,
            Some(Err(err)) => {
                if cancel.is_cancelled() {
                    return Err(EngineError::new(
                        ErrorCode::Cancelled,
                        "authentication flow cancelled",
                    )
                    .with_detail("provider_id", provider_id.as_str()));
                }
                return Err(err);
            }
        };

        let auth_url = handle.auth_url().to_string();
        if auth_url.trim().is_empty() {
            return Err(EngineError::new(
                ErrorCode::ProtocolError,
                "oauth provider returned blank auth_url",
            )
            .with_detail("provider_id", provider_id.as_str()));
        }
        let user_code = match handle.user_code() {
            Some(code) if code.trim().is_empty() => {
                return Err(EngineError::new(
                    ErrorCode::ProtocolError,
                    "oauth provider returned blank user_code",
                )
                .with_detail("provider_id", provider_id.as_str()));
            }
            Some(code) => Some(code.to_string()),
            None => None,
        };

        let started = AuthFlowStart {
            provider_id: provider_id.clone(),
            auth_url,
            user_code,
        };
        let exit_guard = {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if cancel.is_cancelled() {
                return Err(EngineError::new(
                    ErrorCode::Cancelled,
                    "authentication flow cancelled",
                )
                .with_detail("provider_id", provider_id.as_str()));
            }
            let done_rx = match state.active_flows.get(provider_id) {
                Some(slot) if slot.flow_id() == flow_id => slot.done_rx(),
                _ => {
                    return Err(EngineError::new(
                        ErrorCode::Cancelled,
                        "authentication flow cancelled",
                    )
                    .with_detail("provider_id", provider_id.as_str()));
                }
            };
            let started_at_ms = self.inner.clock.now_ms();
            let done_tx = start_guard.take_for_running();
            state.active_flows.insert(
                provider_id.clone(),
                FlowSlot::Running {
                    flow_id,
                    cancel: cancel.clone(),
                    done_rx,
                },
            );
            self.inner.emit_event_at(
                started_at_ms,
                EngineEvent::AuthFlow(AuthFlowEvent::Started {
                    provider_id: provider_id.clone(),
                }),
            );
            FlowExitGuard {
                inner: Arc::clone(&self.inner),
                provider_id: provider_id.clone(),
                flow_id,
                cancel: cancel.clone(),
                done_tx: Some(done_tx),
            }
        };

        tokio::spawn(run_auth_flow_task(AuthTaskParams {
            inner: Arc::clone(&self.inner),
            provider_id: provider_id.clone(),
            connection_id,
            provider,
            credential_store,
            handle,
            cancel,
            exit_guard,
        }));

        Ok(started)
    }

    pub(crate) async fn cancel_auth_flow(&self, provider_id: &ProviderId) -> Result<()> {
        let mut done_rx = {
            let state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            let Some(slot) = state.active_flows.get(provider_id) else {
                return Err(EngineError::new(
                    ErrorCode::NotFound,
                    "no active authentication flow for provider",
                )
                .with_detail("provider_id", provider_id.as_str()));
            };
            slot.cancel_if_cancellable();
            slot.done_rx()
        };

        let _ = done_rx.wait_for(|done| *done).await;
        Ok(())
    }

    pub(crate) async fn logout(&self, provider_id: &ProviderId) -> Result<()> {
        let Some(store) = self.inner.credential_store.as_ref().map(Arc::clone) else {
            return Err(EngineError::new(
                ErrorCode::UnsupportedCapability,
                "credential store is not configured",
            ));
        };

        let op_guard = self.inner.op_locks.lock(provider_id).await;
        let active_done_rx = {
            let state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            state.active_flows.get(provider_id).map(|slot| {
                slot.cancel_if_cancellable();
                slot.done_rx()
            })
        };

        let key = oauth_credential_key(provider_id);
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            let _op_guard = op_guard;
            if let Some(mut done_rx) = active_done_rx {
                let _ = done_rx.wait_for(|done| *done).await;
            }
            let result = store.delete(&key).await.map(|_| ());
            let _ = tx.send(result);
        });
        rx.await.unwrap_or_else(|_| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "logout deletion task terminated unexpectedly",
            ))
        })
    }
}

impl Drop for AuthManager {
    fn drop(&mut self) {
        {
            let mut hub = self
                .inner
                .events
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            hub.close_channels();
        }
        let state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        for slot in state.active_flows.values() {
            slot.cancel_if_cancellable();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use mewmal_core::ApiFormat;

    use super::*;

    fn decode_credential_key_segment(encoded: &str) -> Result<String> {
        let mut decoded = String::with_capacity(encoded.len());
        let bytes = encoded.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            match bytes[index] {
                b':' => {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "credential key segment contains unescaped delimiter",
                    ));
                }
                b'%' => {
                    if index + 2 >= bytes.len() {
                        return Err(EngineError::new(
                            ErrorCode::InvalidInput,
                            "credential key segment contains truncated escape sequence",
                        ));
                    }
                    match &encoded[index..index + 3] {
                        "%25" => decoded.push('%'),
                        "%3A" => decoded.push(':'),
                        _ => {
                            return Err(EngineError::new(
                                ErrorCode::InvalidInput,
                                "credential key segment contains unsupported escape sequence",
                            ));
                        }
                    }
                    index += 3;
                }
                _ => {
                    let ch = encoded[index..].chars().next().unwrap();
                    decoded.push(ch);
                    index += ch.len_utf8();
                }
            }
        }
        Ok(decoded)
    }

    fn parse_oauth_credential_key(key: &str) -> Result<(ProviderId, Option<ConnectionId>)> {
        let rest = key.strip_prefix("oauth:").ok_or_else(|| {
            EngineError::new(
                ErrorCode::InvalidInput,
                "credential key missing oauth prefix",
            )
        })?;
        let mut parts = rest.split(':');
        let provider_raw = parts.next().ok_or_else(|| {
            EngineError::new(ErrorCode::InvalidInput, "credential key missing provider")
        })?;
        let provider_id = ProviderId::parse(decode_credential_key_segment(provider_raw)?)?;
        let connection_id = match (parts.next(), parts.next()) {
            (None, _) => None,
            (Some(conn_raw), None) => Some(ConnectionId::parse(decode_credential_key_segment(
                conn_raw,
            )?)?),
            (Some(_), Some(_)) => {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "credential key has too many segments",
                ));
            }
        };
        Ok((provider_id, connection_id))
    }

    #[test]
    fn oauth_credential_key_uses_injective_reversible_segment_encoding() {
        let cases = [
            ("synthetic-oauth", "oauth:synthetic-oauth"),
            ("openai_codex", "oauth:openai_codex"),
            ("a:b%c", "oauth:a%3Ab%25c"),
            ("a%b%c", "oauth:a%25b%25c"),
            ("a:b:c", "oauth:a%3Ab%3Ac"),
            ("a%3Ab", "oauth:a%253Ab"),
            ("a%25b", "oauth:a%2525b"),
            ("日:本%語", "oauth:日%3A本%25語"),
        ];
        let mut encoded_keys = HashSet::new();
        for (raw, expected) in cases {
            let pid = ProviderId::parse(raw).unwrap();
            let key = oauth_credential_key(&pid);
            assert_eq!(key, expected, "{raw}");
            assert!(encoded_keys.insert(key.clone()), "collision for {raw}");
            let (decoded_pid, decoded_conn) = parse_oauth_credential_key(&key).unwrap();
            assert_eq!(decoded_pid, pid);
            assert_eq!(decoded_conn, None);
        }

        let single_colon = oauth_credential_key(&ProviderId::parse("a:b").unwrap());
        let future_multi = format!(
            "oauth:{}:{}",
            encode_credential_key_segment("a"),
            encode_credential_key_segment("b")
        );
        assert_ne!(single_colon, future_multi);
        assert_eq!(
            parse_oauth_credential_key(&single_colon).unwrap(),
            (ProviderId::parse("a:b").unwrap(), None)
        );
        assert_eq!(
            parse_oauth_credential_key(&future_multi).unwrap(),
            (
                ProviderId::parse("a").unwrap(),
                Some(ConnectionId::parse("b").unwrap())
            )
        );

        assert_eq!(
            decode_credential_key_segment("bad%2").unwrap_err().code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            decode_credential_key_segment("bad%2F").unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn resolve_auth_connection_id_handles_zero_one_and_ambiguous_profiles() {
        let pid = ProviderId::parse("synthetic-oauth").unwrap();
        let other = ProviderId::parse("other-provider").unwrap();

        let empty = HashMap::new();
        assert_eq!(
            resolve_auth_connection_id(&pid, &empty).unwrap().as_str(),
            "synthetic-oauth"
        );

        let mut single = HashMap::new();
        let conn_a = ConnectionId::parse("conn-a").unwrap();
        single.insert(
            conn_a.clone(),
            ConnectionProfile {
                id: conn_a.clone(),
                provider_id: Some(pid.clone()),
                default_api_format: ApiFormat::Responses,
                auto_api_format: false,
            },
        );
        let conn_other = ConnectionId::parse("conn-other").unwrap();
        single.insert(
            conn_other.clone(),
            ConnectionProfile {
                id: conn_other,
                provider_id: Some(other),
                default_api_format: ApiFormat::Responses,
                auto_api_format: false,
            },
        );
        assert_eq!(resolve_auth_connection_id(&pid, &single).unwrap(), conn_a);

        let mut multi = single;
        let conn_b = ConnectionId::parse("conn-b").unwrap();
        multi.insert(
            conn_b.clone(),
            ConnectionProfile {
                id: conn_b,
                provider_id: Some(pid.clone()),
                default_api_format: ApiFormat::CodexResponses,
                auto_api_format: false,
            },
        );
        let err = resolve_auth_connection_id(&pid, &multi).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidConfiguration);
        assert_eq!(err.details["match_count"], 2);
    }

    #[test]
    fn resolve_auth_connection_id_rejects_fallback_owned_by_another_provider() {
        let pid = ProviderId::parse("alpha").unwrap();
        let other = ProviderId::parse("beta").unwrap();
        let mut connections = HashMap::new();
        let colliding = ConnectionId::parse("alpha").unwrap();
        connections.insert(
            colliding.clone(),
            ConnectionProfile {
                id: colliding,
                provider_id: Some(other),
                default_api_format: ApiFormat::Responses,
                auto_api_format: false,
            },
        );
        let err = resolve_auth_connection_id(&pid, &connections).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidConfiguration);
        assert_eq!(err.details["connection_id"], "alpha");
        assert_eq!(err.details["existing_provider_id"], "beta");
    }
}
