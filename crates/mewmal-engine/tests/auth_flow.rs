use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::Duration;

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, AuthFlowEvent, AuthFlowStart, BoxEventStream, ConnectionId, EngineError,
    EngineEvent, ErrorCode, EventEnvelope, ProviderId, Record, Result, SessionHeader, SessionId,
    SessionMetadata,
    ports::{
        AuthHeader, AuthIdentity, CatalogModel, Credential, CredentialStore, Engine,
        OAuthCredentials, OAuthFlowHandle, OAuthMethod, OAuthProvider, SessionFilter,
        SessionObserver, SessionStore, SessionSummary, SessionWriter,
    },
};
use mewmal_engine::{Clock, ConnectionProfile, EngineBuilder, EngineConfig};
use serde_json::{Map, json};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

fn block_on<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_multi_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(future)
}

fn block_on_paused<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .unwrap()
        .block_on(future)
}

async fn next_event(stream: &mut BoxEventStream) -> Option<EventEnvelope> {
    tokio::time::timeout(
        Duration::from_secs(5),
        std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)),
    )
    .await
    .expect("timed out waiting for event")
}

async fn next_envelope(stream: &mut BoxEventStream) -> EventEnvelope {
    next_event(stream)
        .await
        .expect("event stream closed unexpectedly")
}

async fn race_with_cancel<F: Future>(cancel: &CancellationToken, future: F) -> Option<F::Output> {
    let mut cancelled = pin!(cancel.cancelled());
    let mut future = pin!(future);
    std::future::poll_fn(|cx| {
        if cancelled.as_mut().poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        match future.as_mut().poll(cx) {
            Poll::Ready(out) => Poll::Ready(Some(out)),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

async fn poll_once<F: Future>(mut future: Pin<&mut F>) -> Poll<F::Output> {
    std::future::poll_fn(|cx| Poll::Ready(future.as_mut().poll(cx))).await
}

async fn poll_until_signal<F: Future>(future: F, signal: oneshot::Receiver<()>) {
    let mut future = pin!(future);
    let mut signal = pin!(signal);
    tokio::time::timeout(
        Duration::from_secs(5),
        std::future::poll_fn(|cx| {
            if signal.as_mut().poll(cx).is_ready() {
                return Poll::Ready(());
            }
            if future.as_mut().poll(cx).is_ready() {
                panic!("future unexpectedly completed before signal");
            }
            Poll::Pending
        }),
    )
    .await
    .expect("timed out waiting for signal while polling future");
}

struct StubSessionStore;

#[async_trait]
impl SessionStore for StubSessionStore {
    async fn create(
        &self,
        _header: SessionHeader,
        _initial_records: Vec<Record>,
        _metadata: SessionMetadata,
    ) -> Result<Box<dyn SessionWriter>> {
        Err(EngineError::new(
            ErrorCode::UnsupportedCapability,
            "not used in auth flow tests",
        ))
    }

    async fn open(&self, _session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
        Err(EngineError::new(
            ErrorCode::UnsupportedCapability,
            "not used in auth flow tests",
        ))
    }

    async fn list(&self, _filter: SessionFilter) -> Result<Vec<SessionSummary>> {
        Ok(Vec::new())
    }

    async fn delete(&self, _session_id: SessionId) -> Result<bool> {
        Ok(false)
    }
}

struct StepClock {
    now: AtomicU64,
}

impl StepClock {
    fn new(start: u64) -> Self {
        Self {
            now: AtomicU64::new(start),
        }
    }
}

impl Clock for StepClock {
    fn now_ms(&self) -> u64 {
        self.now.fetch_add(1, Ordering::SeqCst)
    }
}

struct RecordingObserver {
    tx: mpsc::UnboundedSender<EventEnvelope>,
}

impl RecordingObserver {
    fn new() -> (Self, mpsc::UnboundedReceiver<EventEnvelope>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self { tx }, rx)
    }
}

#[async_trait]
impl SessionObserver for RecordingObserver {
    fn name(&self) -> &str {
        "recording-observer"
    }

    async fn on_event(&self, envelope: &EventEnvelope) {
        let _ = self.tx.send(envelope.clone());
    }
}

struct OpGate {
    entered: oneshot::Sender<()>,
    release: oneshot::Receiver<Result<()>>,
}

#[derive(Default)]
struct InMemoryCredentialStore {
    entries: Mutex<HashMap<String, Credential>>,
    set_gates: Mutex<VecDeque<OpGate>>,
    delete_gates: Mutex<VecDeque<OpGate>>,
    set_calls: AtomicUsize,
    delete_calls: AtomicUsize,
    in_flight_set: AtomicBool,
    fail_next_set: Mutex<Option<EngineError>>,
    fail_next_delete: Mutex<Option<EngineError>>,
}

impl InMemoryCredentialStore {
    fn put_sync(&self, key: &str, credential: Credential) {
        self.entries
            .lock()
            .unwrap()
            .insert(key.to_string(), credential);
    }

    fn get_sync(&self, key: &str) -> Option<Credential> {
        self.entries.lock().unwrap().get(key).cloned()
    }

    fn queue_set_gate(&self) -> (oneshot::Receiver<()>, oneshot::Sender<Result<()>>) {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        self.set_gates.lock().unwrap().push_back(OpGate {
            entered: entered_tx,
            release: release_rx,
        });
        (entered_rx, release_tx)
    }

    fn queue_delete_gate(&self) -> (oneshot::Receiver<()>, oneshot::Sender<Result<()>>) {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        self.delete_gates.lock().unwrap().push_back(OpGate {
            entered: entered_tx,
            release: release_rx,
        });
        (entered_rx, release_tx)
    }

    fn set_next_set_error(&self, err: EngineError) {
        *self.fail_next_set.lock().unwrap() = Some(err);
    }

    fn set_next_delete_error(&self, err: EngineError) {
        *self.fail_next_delete.lock().unwrap() = Some(err);
    }
}

#[async_trait]
impl CredentialStore for InMemoryCredentialStore {
    async fn get(&self, key: &str) -> Result<Option<Credential>> {
        Ok(self.entries.lock().unwrap().get(key).cloned())
    }

    async fn set(&self, key: &str, credential: &Credential) -> Result<()> {
        self.set_calls.fetch_add(1, Ordering::SeqCst);
        self.in_flight_set.store(true, Ordering::SeqCst);
        let gate = self.set_gates.lock().unwrap().pop_front();
        if let Some(gate) = gate {
            let _ = gate.entered.send(());
            let release = gate.release.await.unwrap();
            if let Err(err) = release {
                self.in_flight_set.store(false, Ordering::SeqCst);
                return Err(err);
            }
        }
        if let Some(err) = self.fail_next_set.lock().unwrap().take() {
            self.in_flight_set.store(false, Ordering::SeqCst);
            return Err(err);
        }
        self.entries
            .lock()
            .unwrap()
            .insert(key.to_string(), credential.clone());
        self.in_flight_set.store(false, Ordering::SeqCst);
        Ok(())
    }

    async fn delete(&self, key: &str) -> Result<bool> {
        assert!(
            !self.in_flight_set.load(Ordering::SeqCst),
            "delete started while set was still in flight"
        );
        self.delete_calls.fetch_add(1, Ordering::SeqCst);
        let gate = self.delete_gates.lock().unwrap().pop_front();
        if let Some(gate) = gate {
            let _ = gate.entered.send(());
            gate.release.await.unwrap()?;
        }
        if let Some(err) = self.fail_next_delete.lock().unwrap().take() {
            return Err(err);
        }
        Ok(self.entries.lock().unwrap().remove(key).is_some())
    }

    async fn list_keys(&self) -> Result<Vec<String>> {
        let mut keys: Vec<String> = self.entries.lock().unwrap().keys().cloned().collect();
        keys.sort();
        Ok(keys)
    }
}

enum WaitBehavior {
    Immediate(Result<(OAuthCredentials, Option<AuthIdentity>)>),
    Gated {
        entered: Option<oneshot::Sender<()>>,
        release: oneshot::Receiver<Result<(OAuthCredentials, Option<AuthIdentity>)>>,
    },
    HangIgnoreCancel {
        entered: Option<oneshot::Sender<()>>,
    },
    ObserveCancel {
        entered: Option<oneshot::Sender<()>>,
        cancelled: Option<oneshot::Sender<()>>,
    },
    Panic,
}

struct ControlledFlowHandle {
    auth_url: String,
    user_code: Option<String>,
    behavior: Option<Box<WaitBehavior>>,
    dropped: Option<Arc<AtomicBool>>,
}

impl ControlledFlowHandle {
    fn with_drop_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.dropped = Some(flag);
        self
    }
}

impl Drop for ControlledFlowHandle {
    fn drop(&mut self) {
        if let Some(flag) = &self.dropped {
            flag.store(true, Ordering::SeqCst);
        }
    }
}

#[async_trait]
impl OAuthFlowHandle for ControlledFlowHandle {
    fn auth_url(&self) -> &str {
        &self.auth_url
    }

    fn user_code(&self) -> Option<&str> {
        self.user_code.as_deref()
    }

    async fn wait_for_completion(
        &mut self,
        cancel: CancellationToken,
    ) -> Result<(OAuthCredentials, Option<AuthIdentity>)> {
        match *self
            .behavior
            .take()
            .expect("wait_for_completion called twice")
        {
            WaitBehavior::Immediate(result) => result,
            WaitBehavior::Gated { entered, release } => {
                if let Some(tx) = entered {
                    let _ = tx.send(());
                }
                match race_with_cancel(&cancel, release).await {
                    None => Err(EngineError::new(ErrorCode::Cancelled, "handle cancelled")),
                    Some(res) => res.unwrap(),
                }
            }
            WaitBehavior::HangIgnoreCancel { entered } => {
                if let Some(tx) = entered {
                    let _ = tx.send(());
                }
                std::future::pending::<Result<(OAuthCredentials, Option<AuthIdentity>)>>().await
            }
            WaitBehavior::ObserveCancel { entered, cancelled } => {
                if let Some(tx) = cancelled {
                    let token = cancel.clone();
                    tokio::spawn(async move {
                        token.cancelled().await;
                        let _ = tx.send(());
                    });
                }
                if let Some(tx) = entered {
                    let _ = tx.send(());
                }
                cancel.cancelled().await;
                Err(EngineError::new(ErrorCode::Cancelled, "observed cancel"))
            }
            WaitBehavior::Panic => {
                panic!("simulated oauth handle panic");
            }
        }
    }
}

enum StartBehavior {
    Immediate(Result<ControlledFlowHandle>),
    Gated {
        entered: oneshot::Sender<()>,
        release: oneshot::Receiver<Result<ControlledFlowHandle>>,
        ignore_cancel: bool,
        cancel_token_out: Option<oneshot::Sender<CancellationToken>>,
    },
}

enum IdentityBehavior {
    Immediate(Result<Option<AuthIdentity>>),
    Gated {
        entered: oneshot::Sender<()>,
        release: oneshot::Receiver<Result<Option<AuthIdentity>>>,
        ignore_cancel: bool,
    },
}

struct FakeOAuthProvider {
    id: ProviderId,
    methods: Vec<OAuthMethod>,
    starts: Mutex<VecDeque<StartBehavior>>,
    identities: Mutex<VecDeque<IdentityBehavior>>,
    observed_methods: Mutex<Vec<OAuthMethod>>,
    start_calls: AtomicUsize,
    fetch_identity_calls: AtomicUsize,
}

impl FakeOAuthProvider {
    fn new(id: &str, methods: Vec<OAuthMethod>) -> Arc<Self> {
        Arc::new(Self {
            id: ProviderId::parse(id).unwrap(),
            methods,
            starts: Mutex::new(VecDeque::new()),
            identities: Mutex::new(VecDeque::new()),
            observed_methods: Mutex::new(Vec::new()),
            start_calls: AtomicUsize::new(0),
            fetch_identity_calls: AtomicUsize::new(0),
        })
    }

    fn queue_start(&self, behavior: StartBehavior) {
        self.starts.lock().unwrap().push_back(behavior);
    }

    fn queue_identity(&self, behavior: IdentityBehavior) {
        self.identities.lock().unwrap().push_back(behavior);
    }

    fn observed_methods(&self) -> Vec<OAuthMethod> {
        self.observed_methods.lock().unwrap().clone()
    }
}

#[async_trait]
impl OAuthProvider for FakeOAuthProvider {
    fn id(&self) -> &ProviderId {
        &self.id
    }

    fn display_name(&self) -> &str {
        self.id.as_str()
    }

    fn supported_methods(&self) -> &[OAuthMethod] {
        &self.methods
    }

    async fn start_flow(
        &self,
        method: OAuthMethod,
        cancel: CancellationToken,
    ) -> Result<Box<dyn OAuthFlowHandle>> {
        self.start_calls.fetch_add(1, Ordering::SeqCst);
        self.observed_methods.lock().unwrap().push(method);
        let behavior = self
            .starts
            .lock()
            .unwrap()
            .pop_front()
            .expect("no queued start_flow behavior");
        match behavior {
            StartBehavior::Immediate(res) => {
                res.map(|handle| Box::new(handle) as Box<dyn OAuthFlowHandle>)
            }
            StartBehavior::Gated {
                entered,
                release,
                ignore_cancel,
                cancel_token_out,
            } => {
                if let Some(tx) = cancel_token_out {
                    let _ = tx.send(cancel.clone());
                }
                let _ = entered.send(());
                if ignore_cancel {
                    let res = release.await.unwrap();
                    res.map(|handle| Box::new(handle) as Box<dyn OAuthFlowHandle>)
                } else {
                    match race_with_cancel(&cancel, release).await {
                        None => Err(EngineError::new(
                            ErrorCode::Cancelled,
                            "start_flow cancelled",
                        )),
                        Some(res) => res
                            .unwrap()
                            .map(|handle| Box::new(handle) as Box<dyn OAuthFlowHandle>),
                    }
                }
            }
        }
    }

    async fn refresh(
        &self,
        _current: &OAuthCredentials,
        _cancel: CancellationToken,
    ) -> Result<OAuthCredentials> {
        Err(EngineError::new(
            ErrorCode::UnsupportedCapability,
            "refresh not used in engine auth flow tests",
        ))
    }

    fn auth_headers(&self, _credentials: &OAuthCredentials) -> Result<Vec<AuthHeader>> {
        Ok(Vec::new())
    }

    async fn fetch_identity(
        &self,
        _credentials: &OAuthCredentials,
        cancel: CancellationToken,
    ) -> Result<Option<AuthIdentity>> {
        self.fetch_identity_calls.fetch_add(1, Ordering::SeqCst);
        let behavior = self
            .identities
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(IdentityBehavior::Immediate(Ok(None)));
        match behavior {
            IdentityBehavior::Immediate(res) => res,
            IdentityBehavior::Gated {
                entered,
                release,
                ignore_cancel,
            } => {
                let _ = entered.send(());
                if ignore_cancel {
                    release.await.unwrap()
                } else {
                    match race_with_cancel(&cancel, release).await {
                        None => Err(EngineError::new(
                            ErrorCode::Cancelled,
                            "fetch_identity cancelled",
                        )),
                        Some(res) => res.unwrap(),
                    }
                }
            }
        }
    }

    async fn discover_models(
        &self,
        _credentials: &OAuthCredentials,
        _cancel: CancellationToken,
    ) -> Result<Option<Vec<CatalogModel>>> {
        Ok(None)
    }
}

fn sample_credentials(token: &str) -> OAuthCredentials {
    let mut metadata = Map::new();
    metadata.insert("tenant_id".into(), json!("tenant-42"));
    metadata.insert("scopes".into(), json!(["read", "write"]));
    OAuthCredentials {
        access_token: token.into(),
        refresh_token: Some("refresh-1".into()),
        expires_at_secs: Some(1_950_000_000),
        metadata,
    }
}

fn sample_identity(email: &str) -> AuthIdentity {
    let mut extra = Map::new();
    extra.insert("org".into(), json!("acme-synth"));
    AuthIdentity {
        subject: Some("sub-99".into()),
        email: Some(email.into()),
        plan: Some("tier-a".into()),
        extra,
    }
}

fn sample_handle(
    url: &str,
    user_code: Option<&str>,
    behavior: WaitBehavior,
) -> ControlledFlowHandle {
    ControlledFlowHandle {
        auth_url: url.into(),
        user_code: user_code.map(str::to_string),
        behavior: Some(Box::new(behavior)),
        dropped: None,
    }
}

fn connection_profile(id: &str, provider_id: Option<&str>) -> ConnectionProfile {
    ConnectionProfile {
        id: ConnectionId::parse(id).unwrap(),
        provider_id: provider_id.map(|pid| ProviderId::parse(pid).unwrap()),
        default_api_format: ApiFormat::Responses,
        auto_api_format: false,
    }
}

#[test]
fn engine_builder_build_succeeds_outside_tokio_runtime_and_delivers_observer_events() {
    let cred_store = Arc::new(InMemoryCredentialStore::default());
    let provider = FakeOAuthProvider::new("synth-a", vec![OAuthMethod::BrowserPkce]);
    provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
        "https://auth.example.test/start",
        None,
        WaitBehavior::Immediate(Ok((
            sample_credentials("tok-1"),
            Some(sample_identity("a@example.test")),
        ))),
    ))));
    let (observer, mut observed_rx) = RecordingObserver::new();

    let engine = EngineBuilder::new(Arc::new(StubSessionStore))
        .with_clock(Arc::new(StepClock::new(1_000)))
        .with_credential_store(cred_store)
        .with_oauth_provider(provider)
        .with_connection(connection_profile("conn-synth-a", Some("synth-a")))
        .with_observer(Arc::new(observer))
        .build()
        .unwrap();

    block_on(async move {
        let pid = ProviderId::parse("synth-a").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();
        let started = engine.start_auth_flow(&pid, None).await.unwrap();
        assert_eq!(
            started,
            AuthFlowStart {
                provider_id: pid.clone(),
                auth_url: "https://auth.example.test/start".into(),
                user_code: None,
            }
        );

        let e1 = next_envelope(&mut stream).await;
        let e2 = next_envelope(&mut stream).await;
        assert_eq!(e1.seq, 1);
        assert_eq!(e1.session_id, None);
        assert_eq!(e2.seq, 2);
        assert_eq!(e2.session_id, None);

        let o1 = tokio::time::timeout(Duration::from_secs(5), observed_rx.recv())
            .await
            .expect("observer did not receive first global auth event")
            .expect("observer channel closed early");
        let o2 = tokio::time::timeout(Duration::from_secs(5), observed_rx.recv())
            .await
            .expect("observer did not receive second global auth event")
            .expect("observer channel closed early");
        assert_eq!(o1, e1);
        assert_eq!(o2, e2);
    });
}

#[test]
fn start_auth_flow_validates_store_provider_method_and_connection_resolution() {
    block_on(async {
        let missing_profile_err = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_oauth_provider(FakeOAuthProvider::new(
                "missing-profile",
                vec![OAuthMethod::BrowserPkce],
            ))
            .build()
            .err()
            .unwrap();
        assert_eq!(missing_profile_err.code, ErrorCode::InvalidConfiguration);
        assert_eq!(
            missing_profile_err.details["provider_id"],
            "missing-profile"
        );
        assert_eq!(missing_profile_err.details["match_count"], 0);

        let typo_profile_err = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_oauth_provider(FakeOAuthProvider::new(
                "provider-alpha",
                vec![OAuthMethod::BrowserPkce],
            ))
            .with_connection(connection_profile("provider-alpha", Some("provider-alpa")))
            .build()
            .err()
            .unwrap();
        assert_eq!(typo_profile_err.code, ErrorCode::InvalidConfiguration);
        assert_eq!(typo_profile_err.details["provider_id"], "provider-alpha");
        assert_eq!(typo_profile_err.details["match_count"], 0);

        let ambiguous_profile_err = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_oauth_provider(FakeOAuthProvider::new(
                "ambiguous-p",
                vec![OAuthMethod::BrowserPkce],
            ))
            .with_connection(connection_profile("conn-amb-2", Some("ambiguous-p")))
            .with_connection(connection_profile("conn-amb-1", Some("ambiguous-p")))
            .build()
            .err()
            .unwrap();
        assert_eq!(ambiguous_profile_err.code, ErrorCode::InvalidConfiguration);
        assert_eq!(ambiguous_profile_err.details["provider_id"], "ambiguous-p");
        assert_eq!(ambiguous_profile_err.details["match_count"], 2);
        assert_eq!(
            ambiguous_profile_err.details["connection_ids"],
            json!(["conn-amb-1", "conn-amb-2"])
        );

        let pid = ProviderId::parse("synth-oauth").unwrap();
        let empty_methods = FakeOAuthProvider::new("empty-methods", Vec::new());
        let no_store_engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_oauth_provider(FakeOAuthProvider::new(
                "synth-oauth",
                vec![OAuthMethod::BrowserPkce],
            ))
            .with_connection(connection_profile("conn-synth-oauth", Some("synth-oauth")))
            .build()
            .unwrap();
        assert_eq!(
            no_store_engine
                .start_auth_flow(&pid, None)
                .await
                .unwrap_err()
                .code,
            ErrorCode::UnsupportedCapability
        );

        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let single_provider = FakeOAuthProvider::new(
            "single-p",
            vec![OAuthMethod::BrowserPkce, OAuthMethod::DeviceCode],
        );
        single_provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/single-default",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-single-1"),
                Some(sample_identity("s1@example.test")),
            ))),
        ))));
        single_provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/single-device",
            Some("CODE-777"),
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-single-2"),
                Some(sample_identity("s2@example.test")),
            ))),
        ))));

        let engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
            .with_oauth_provider(empty_methods)
            .with_oauth_provider(Arc::clone(&single_provider) as Arc<dyn OAuthProvider>)
            .with_connection(connection_profile("conn-empty", Some("empty-methods")))
            .with_connection(connection_profile("conn-custom", Some("single-p")))
            .with_connection(connection_profile("conn-api-only", Some("api-only-p")))
            .build()
            .unwrap();

        assert_eq!(
            engine
                .start_auth_flow(&ProviderId::parse("unknown-p").unwrap(), None)
                .await
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );
        assert_eq!(
            engine
                .start_auth_flow(&ProviderId::parse("empty-methods").unwrap(), None)
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidConfiguration
        );
        assert_eq!(
            engine
                .start_auth_flow(
                    &ProviderId::parse("single-p").unwrap(),
                    Some(OAuthMethod::Custom("unsupported".into())),
                )
                .await
                .unwrap_err()
                .code,
            ErrorCode::UnsupportedCapability
        );

        let mut stream = engine.subscribe(None).await.unwrap();
        let single_id = ProviderId::parse("single-p").unwrap();
        let first = engine.start_auth_flow(&single_id, None).await.unwrap();
        assert_eq!(first.user_code, None);
        let _ = next_envelope(&mut stream).await;
        let completed_first = next_envelope(&mut stream).await;
        assert_eq!(
            completed_first.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed {
                provider_id: single_id.clone(),
                connection_id: ConnectionId::parse("conn-custom").unwrap(),
            })
        );

        let second = engine
            .start_auth_flow(&single_id, Some(OAuthMethod::DeviceCode))
            .await
            .unwrap();
        assert_eq!(second.user_code.as_deref(), Some("CODE-777"));
        let _ = next_envelope(&mut stream).await;
        let _ = next_envelope(&mut stream).await;
        assert_eq!(
            single_provider.observed_methods(),
            vec![OAuthMethod::BrowserPkce, OAuthMethod::DeviceCode]
        );
    });
}

#[test]
fn start_auth_flow_streams_events_persists_opaque_metadata_and_supports_bounded_replay() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let provider = FakeOAuthProvider::new("synth-oauth", vec![OAuthMethod::DeviceCode]);
        let (wait_entered_tx, wait_entered_rx) = oneshot::channel();
        let (wait_release_tx, wait_release_rx) = oneshot::channel();
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/device",
            Some("ABCD-1234"),
            WaitBehavior::Gated {
                entered: Some(wait_entered_tx),
                release: wait_release_rx,
            },
        ))));
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/device-2",
            Some("EFGH-5678"),
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-2"),
                Some(sample_identity("u2@example.test")),
            ))),
        ))));

        let config = EngineConfig {
            event_buffer_capacity: 2,
            ..EngineConfig::default()
        };
        let engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_config(config)
            .with_clock(Arc::new(StepClock::new(500)))
            .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
            .with_oauth_provider(provider)
            .with_connection(connection_profile("synth-oauth", Some("synth-oauth")))
            .build()
            .unwrap();

        let pid = ProviderId::parse("synth-oauth").unwrap();
        let mut live = engine.subscribe(None).await.unwrap();
        let started = engine
            .start_auth_flow(&pid, Some(OAuthMethod::DeviceCode))
            .await
            .unwrap();
        assert_eq!(started.auth_url, "https://auth.example.test/device");
        assert_eq!(started.user_code.as_deref(), Some("ABCD-1234"));

        wait_entered_rx.await.unwrap();
        let e1 = next_envelope(&mut live).await;
        assert_eq!(e1.seq, 1);
        assert_eq!(e1.session_id, None);
        assert_eq!(
            e1.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started {
                provider_id: pid.clone(),
            })
        );
        let e1_json = serde_json::to_string(&e1).unwrap();
        assert!(!e1_json.contains("https://auth.example.test/device"));
        assert!(!e1_json.contains("ABCD-1234"));

        let creds = sample_credentials("tok-1");
        let identity = sample_identity("u1@example.test");
        wait_release_tx
            .send(Ok((creds.clone(), Some(identity.clone()))))
            .unwrap();

        let e2 = next_envelope(&mut live).await;
        assert_eq!(e2.seq, 2);
        assert_eq!(e2.session_id, None);
        assert_eq!(
            e2.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed {
                provider_id: pid.clone(),
                connection_id: ConnectionId::parse("synth-oauth").unwrap(),
            })
        );

        assert_eq!(
            cred_store.get_sync("oauth:synth-oauth"),
            Some(Credential::OAuth {
                credentials: creds,
                identity: Some(identity),
            })
        );

        let mut replay_all = engine.subscribe(Some(0)).await.unwrap();
        assert_eq!(next_envelope(&mut replay_all).await, e1);
        assert_eq!(next_envelope(&mut replay_all).await, e2);

        let mut replay_tail = engine.subscribe(Some(1)).await.unwrap();
        assert_eq!(next_envelope(&mut replay_tail).await, e2);

        let ahead_err = engine.subscribe(Some(3)).await.err().unwrap();
        assert_eq!(ahead_err.code, ErrorCode::InvalidState);
        assert!(!ahead_err.message.contains("session"));
        assert!(!ahead_err.message.contains("snapshot"));

        let mut caught_up = engine.subscribe(Some(2)).await.unwrap();
        engine.start_auth_flow(&pid, None).await.unwrap();
        let e3 = next_envelope(&mut caught_up).await;
        let e4 = next_envelope(&mut caught_up).await;
        assert_eq!(e3.seq, 3);
        assert_eq!(e4.seq, 4);

        let evicted_err = engine.subscribe(Some(0)).await.err().unwrap();
        assert_eq!(evicted_err.code, ErrorCode::InvalidState);
        assert!(!evicted_err.message.contains("session"));
        assert!(!evicted_err.message.contains("snapshot"));
        assert_eq!(
            engine.subscribe(Some(1)).await.err().unwrap().code,
            ErrorCode::InvalidState
        );
        let mut from_boundary = engine.subscribe(Some(2)).await.unwrap();
        assert_eq!(next_envelope(&mut from_boundary).await.seq, 3);
        assert_eq!(next_envelope(&mut from_boundary).await.seq, 4);
    });
}

#[test]
fn identity_enrichment_fetches_when_missing_and_warns_without_failing_on_error() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let provider = FakeOAuthProvider::new("synth-id", vec![OAuthMethod::BrowserPkce]);

        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/1",
            None,
            WaitBehavior::Immediate(Ok((sample_credentials("tok-1"), None))),
        ))));
        provider.queue_identity(IdentityBehavior::Immediate(Ok(Some(sample_identity(
            "fetched@example.test",
        )))));

        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/2",
            None,
            WaitBehavior::Immediate(Ok((sample_credentials("tok-2"), None))),
        ))));
        provider.queue_identity(IdentityBehavior::Immediate(Err(EngineError::new(
            ErrorCode::ProviderUnavailable,
            "profile endpoint timed out",
        ))));

        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/3",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-3"),
                Some(sample_identity("inline@example.test")),
            ))),
        ))));

        let engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
            .with_oauth_provider(Arc::clone(&provider) as Arc<dyn OAuthProvider>)
            .with_connection(connection_profile("conn-synth-id", Some("synth-id")))
            .build()
            .unwrap();

        let pid = ProviderId::parse("synth-id").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();

        engine.start_auth_flow(&pid, None).await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        assert_eq!(
            cred_store.get_sync("oauth:synth-id"),
            Some(Credential::OAuth {
                credentials: sample_credentials("tok-1"),
                identity: Some(sample_identity("fetched@example.test")),
            })
        );

        engine.start_auth_flow(&pid, None).await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        match next_envelope(&mut stream).await.event {
            EngineEvent::Warning { error } => {
                assert_eq!(error.code, ErrorCode::ProviderUnavailable);
                assert_eq!(error.details["provider_id"], "synth-id");
            }
            other => panic!("expected warning event, got {other:?}"),
        }
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        assert_eq!(
            cred_store.get_sync("oauth:synth-id"),
            Some(Credential::OAuth {
                credentials: sample_credentials("tok-2"),
                identity: None,
            })
        );

        let before_inline = provider.fetch_identity_calls.load(Ordering::SeqCst);
        engine.start_auth_flow(&pid, None).await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        assert_eq!(
            provider.fetch_identity_calls.load(Ordering::SeqCst),
            before_inline
        );
    });
}

#[test]
fn protocol_validation_rejects_blank_auth_url_user_code_and_access_token() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let provider = FakeOAuthProvider::new("synth-proto", vec![OAuthMethod::DeviceCode]);
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "   ",
            None,
            WaitBehavior::Immediate(Ok((sample_credentials("tok"), None))),
        ))));
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/ok",
            Some("   "),
            WaitBehavior::Immediate(Ok((sample_credentials("tok"), None))),
        ))));
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/ok",
            Some("CODE-1"),
            WaitBehavior::Immediate(Ok((sample_credentials("   "), None))),
        ))));

        let engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
            .with_oauth_provider(provider)
            .with_connection(connection_profile("conn-synth-proto", Some("synth-proto")))
            .build()
            .unwrap();

        let pid = ProviderId::parse("synth-proto").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();

        assert_eq!(
            engine.start_auth_flow(&pid, None).await.unwrap_err().code,
            ErrorCode::ProtocolError
        );
        assert_eq!(
            engine.start_auth_flow(&pid, None).await.unwrap_err().code,
            ErrorCode::ProtocolError
        );

        engine.start_auth_flow(&pid, None).await.unwrap();
        let started = next_envelope(&mut stream).await;
        assert_eq!(started.seq, 1);
        assert!(matches!(
            started.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        match next_envelope(&mut stream).await.event {
            EngineEvent::AuthFlow(AuthFlowEvent::Failed { provider_id, error }) => {
                assert_eq!(provider_id, pid);
                assert_eq!(error.code, ErrorCode::ProtocolError);
            }
            other => panic!("expected Failed(ProtocolError), got {other:?}"),
        }
        assert_eq!(cred_store.get_sync("oauth:synth-proto"), None);
        assert_eq!(cred_store.set_calls.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn concurrent_flows_conflict_per_provider_run_in_parallel_across_providers_and_handle_failures() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let provider_a = FakeOAuthProvider::new("prov-a", vec![OAuthMethod::BrowserPkce]);
        let provider_b = FakeOAuthProvider::new("prov-b", vec![OAuthMethod::BrowserPkce]);

        let (start_entered_tx, start_entered_rx) = oneshot::channel();
        let (start_release_tx, start_release_rx) = oneshot::channel();
        let (wait_entered_tx, wait_entered_rx) = oneshot::channel();
        let (wait_release_tx, wait_release_rx) = oneshot::channel();
        provider_a.queue_start(StartBehavior::Gated {
            entered: start_entered_tx,
            release: start_release_rx,
            ignore_cancel: false,
            cancel_token_out: None,
        });
        provider_a.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/a-spontaneous-cancel",
            None,
            WaitBehavior::Immediate(Err(EngineError::new(
                ErrorCode::Cancelled,
                "remote server aborted login",
            ))),
        ))));
        provider_a.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/a-store-fail",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-store-fail"),
                Some(sample_identity("sf@example.test")),
            ))),
        ))));

        provider_b.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/b",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-b"),
                Some(sample_identity("b@example.test")),
            ))),
        ))));

        let engine = Arc::new(
            EngineBuilder::new(Arc::new(StubSessionStore))
                .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
                .with_oauth_provider(Arc::clone(&provider_a) as Arc<dyn OAuthProvider>)
                .with_oauth_provider(provider_b)
                .with_connection(connection_profile("conn-prov-a", Some("prov-a")))
                .with_connection(connection_profile("conn-prov-b", Some("prov-b")))
                .build()
                .unwrap(),
        );

        let pid_a = ProviderId::parse("prov-a").unwrap();
        let pid_b = ProviderId::parse("prov-b").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();

        let start_a_task = {
            let engine = Arc::clone(&engine);
            let pid_a = pid_a.clone();
            tokio::spawn(async move { engine.start_auth_flow(&pid_a, None).await })
        };
        start_entered_rx.await.unwrap();

        assert_eq!(
            engine.start_auth_flow(&pid_a, None).await.unwrap_err().code,
            ErrorCode::Conflict
        );

        engine.start_auth_flow(&pid_b, None).await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { ref provider_id, .. }) if *provider_id == pid_b
        ));
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { ref provider_id, .. }) if *provider_id == pid_b
        ));

        start_release_tx
            .send(Ok(sample_handle(
                "https://auth.example.test/a",
                None,
                WaitBehavior::Gated {
                    entered: Some(wait_entered_tx),
                    release: wait_release_rx,
                },
            )))
            .ok()
            .unwrap();
        start_a_task.await.unwrap().unwrap();
        wait_entered_rx.await.unwrap();

        assert_eq!(
            engine.start_auth_flow(&pid_a, None).await.unwrap_err().code,
            ErrorCode::Conflict
        );

        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { ref provider_id, .. }) if *provider_id == pid_a
        ));
        wait_release_tx
            .send(Err(EngineError::new(ErrorCode::AuthFailed, "denied")))
            .unwrap();
        match next_envelope(&mut stream).await.event {
            EngineEvent::AuthFlow(AuthFlowEvent::Failed { provider_id, error }) => {
                assert_eq!(provider_id, pid_a);
                assert_eq!(error.code, ErrorCode::AuthFailed);
            }
            other => panic!("expected Failed(AuthFailed), got {other:?}"),
        }

        engine.start_auth_flow(&pid_a, None).await.unwrap();
        let _ = next_envelope(&mut stream).await;
        match next_envelope(&mut stream).await.event {
            EngineEvent::AuthFlow(AuthFlowEvent::Failed { provider_id, error }) => {
                assert_eq!(provider_id, pid_a);
                assert_eq!(error.code, ErrorCode::Cancelled);
            }
            other => panic!("expected spontaneous Cancelled to emit Failed, got {other:?}"),
        }

        cred_store.set_next_set_error(EngineError::new(ErrorCode::StorageFailure, "disk full"));
        engine.start_auth_flow(&pid_a, None).await.unwrap();
        let _ = next_envelope(&mut stream).await;
        match next_envelope(&mut stream).await.event {
            EngineEvent::AuthFlow(AuthFlowEvent::Failed { provider_id, error }) => {
                assert_eq!(provider_id, pid_a);
                assert_eq!(error.code, ErrorCode::StorageFailure);
            }
            other => panic!("expected Failed(StorageFailure), got {other:?}"),
        }
        assert_eq!(cred_store.get_sync("oauth:prov-a"), None);
    });
}

#[test]
fn cancel_auth_flow_interrupts_starting_waiting_identity_drop_and_panic_cleanly() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let provider = FakeOAuthProvider::new("synth-cancel", vec![OAuthMethod::BrowserPkce]);

        let (start_entered_tx, start_entered_rx) = oneshot::channel();
        let (_start_release_tx, start_release_rx) = oneshot::channel();
        provider.queue_start(StartBehavior::Gated {
            entered: start_entered_tx,
            release: start_release_rx,
            ignore_cancel: true,
            cancel_token_out: None,
        });

        let hang_handle_dropped = Arc::new(AtomicBool::new(false));
        let (hang_entered_tx, hang_entered_rx) = oneshot::channel();
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/hang",
            None,
            WaitBehavior::HangIgnoreCancel {
                entered: Some(hang_entered_tx),
            },
        )
        .with_drop_flag(Arc::clone(&hang_handle_dropped)))));

        let id_handle_dropped = Arc::new(AtomicBool::new(false));
        let (id_entered_tx, id_entered_rx) = oneshot::channel();
        let (_id_release_tx, id_release_rx) = oneshot::channel();
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/id",
            None,
            WaitBehavior::Immediate(Ok((sample_credentials("tok-id"), None))),
        )
        .with_drop_flag(Arc::clone(&id_handle_dropped)))));
        provider.queue_identity(IdentityBehavior::Gated {
            entered: id_entered_tx,
            release: id_release_rx,
            ignore_cancel: true,
        });

        let (drop_token_tx, drop_token_rx) = oneshot::channel();
        let (drop_entered_tx, drop_entered_rx) = oneshot::channel();
        let (_drop_release_tx, drop_release_rx) = oneshot::channel();
        provider.queue_start(StartBehavior::Gated {
            entered: drop_entered_tx,
            release: drop_release_rx,
            ignore_cancel: false,
            cancel_token_out: Some(drop_token_tx),
        });

        let panic_handle_dropped = Arc::new(AtomicBool::new(false));
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/panic",
            None,
            WaitBehavior::Panic,
        )
        .with_drop_flag(Arc::clone(&panic_handle_dropped)))));

        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/recover",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-ok"),
                Some(sample_identity("ok@example.test")),
            ))),
        ))));

        let engine = Arc::new(
            EngineBuilder::new(Arc::new(StubSessionStore))
                .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
                .with_oauth_provider(provider)
                .with_connection(connection_profile(
                    "conn-synth-cancel",
                    Some("synth-cancel"),
                ))
                .build()
                .unwrap(),
        );
        let pid = ProviderId::parse("synth-cancel").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();

        assert_eq!(
            engine.cancel_auth_flow(&pid).await.unwrap_err().code,
            ErrorCode::NotFound
        );

        let starting_task = {
            let engine = Arc::clone(&engine);
            let pid = pid.clone();
            tokio::spawn(async move { engine.start_auth_flow(&pid, None).await })
        };
        start_entered_rx.await.unwrap();
        engine.cancel_auth_flow(&pid).await.unwrap();
        assert_eq!(
            starting_task.await.unwrap().unwrap_err().code,
            ErrorCode::Cancelled
        );

        engine.start_auth_flow(&pid, None).await.unwrap();
        hang_entered_rx.await.unwrap();
        let e1 = next_envelope(&mut stream).await;
        assert_eq!(e1.seq, 1);
        assert!(matches!(
            e1.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        engine.cancel_auth_flow(&pid).await.unwrap();
        assert!(hang_handle_dropped.load(Ordering::SeqCst));
        assert_eq!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Cancelled {
                provider_id: pid.clone(),
            })
        );

        engine.start_auth_flow(&pid, None).await.unwrap();
        id_entered_rx.await.unwrap();
        assert!(id_handle_dropped.load(Ordering::SeqCst));
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        engine.cancel_auth_flow(&pid).await.unwrap();
        assert_eq!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Cancelled {
                provider_id: pid.clone(),
            })
        );
        assert_eq!(cred_store.get_sync("oauth:synth-cancel"), None);

        poll_until_signal(engine.start_auth_flow(&pid, None), drop_entered_rx).await;
        let dropped_token = drop_token_rx.await.unwrap();
        assert!(dropped_token.is_cancelled());

        engine.start_auth_flow(&pid, None).await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        match next_envelope(&mut stream).await.event {
            EngineEvent::AuthFlow(AuthFlowEvent::Failed { provider_id, error }) => {
                assert_eq!(provider_id, pid);
                assert_eq!(error.code, ErrorCode::Internal);
            }
            other => panic!("expected Failed(Internal) after panic, got {other:?}"),
        }
        assert!(panic_handle_dropped.load(Ordering::SeqCst));

        engine.start_auth_flow(&pid, None).await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        assert!(cred_store.get_sync("oauth:synth-cancel").is_some());
    });
}

#[test]
fn logout_serializes_with_in_flight_set_and_start_and_is_cancel_safe() {
    block_on_paused(async {
        let no_store_engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .build()
            .unwrap();
        let pid = ProviderId::parse("synth-logout").unwrap();
        assert_eq!(
            no_store_engine.logout(&pid).await.unwrap_err().code,
            ErrorCode::UnsupportedCapability
        );

        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let unregistered = ProviderId::parse("unregistered-p").unwrap();
        cred_store.put_sync(
            "oauth:unregistered-p",
            Credential::OAuth {
                credentials: sample_credentials("stale"),
                identity: None,
            },
        );

        let provider = FakeOAuthProvider::new("synth-logout", vec![OAuthMethod::BrowserPkce]);
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/in-flight-set",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-in-flight"),
                Some(sample_identity("in-flight@example.test")),
            ))),
        ))));
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/in-flight-set-dropped-logout",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-in-flight-2"),
                Some(sample_identity("in-flight-2@example.test")),
            ))),
        ))));
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/after-dropped-logout",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-fresh"),
                Some(sample_identity("fresh@example.test")),
            ))),
        ))));

        let engine = Arc::new(
            EngineBuilder::new(Arc::new(StubSessionStore))
                .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
                .with_oauth_provider(Arc::clone(&provider) as Arc<dyn OAuthProvider>)
                .with_connection(connection_profile(
                    "conn-synth-logout",
                    Some("synth-logout"),
                ))
                .build()
                .unwrap(),
        );
        let mut stream = engine.subscribe(None).await.unwrap();

        engine.logout(&unregistered).await.unwrap();
        assert_eq!(cred_store.get_sync("oauth:unregistered-p"), None);
        engine.logout(&unregistered).await.unwrap();

        let (set_entered_rx, set_release_tx) = cred_store.queue_set_gate();
        engine.start_auth_flow(&pid, None).await.unwrap();
        set_entered_rx.await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));

        let (mut del_entered_rx, del_release_tx) = cred_store.queue_delete_gate();
        let mut logout_fut = pin!(engine.logout(&pid));
        assert!(poll_once(logout_fut.as_mut()).await.is_pending());
        tokio::time::sleep(Duration::from_millis(1)).await;
        {
            let mut blocked_start = pin!(engine.start_auth_flow(&pid, None));
            assert!(poll_once(blocked_start.as_mut()).await.is_pending());
        }
        assert!(matches!(
            del_entered_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        set_release_tx.send(Ok(())).unwrap();
        tokio::time::timeout(Duration::from_secs(5), del_entered_rx)
            .await
            .expect("delete did not start after set finished")
            .unwrap();
        assert!(cred_store.get_sync("oauth:synth-logout").is_some());
        del_release_tx.send(Ok(())).unwrap();
        logout_fut.await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        assert_eq!(cred_store.get_sync("oauth:synth-logout"), None);

        let (set2_entered_rx, set2_release_tx) = cred_store.queue_set_gate();
        engine.start_auth_flow(&pid, None).await.unwrap();
        set2_entered_rx.await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));

        let (mut del2_entered_rx, del2_release_tx) = cred_store.queue_delete_gate();
        {
            let mut dropped_logout = pin!(engine.logout(&pid));
            assert!(poll_once(dropped_logout.as_mut()).await.is_pending());
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert!(matches!(
            del2_entered_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        let mut start_after_drop = pin!(engine.start_auth_flow(&pid, None));
        assert!(poll_once(start_after_drop.as_mut()).await.is_pending());

        set2_release_tx.send(Ok(())).unwrap();
        tokio::time::timeout(Duration::from_secs(5), del2_entered_rx)
            .await
            .expect("dropped logout did not run delete after set completed")
            .unwrap();
        assert!(cred_store.get_sync("oauth:synth-logout").is_some());
        let starts_before_release = provider.start_calls.load(Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert!(poll_once(start_after_drop.as_mut()).await.is_pending());
        assert_eq!(
            provider.start_calls.load(Ordering::SeqCst),
            starts_before_release
        );

        del2_release_tx.send(Ok(())).unwrap();
        start_after_drop.await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        match cred_store.get_sync("oauth:synth-logout") {
            Some(Credential::OAuth { credentials, .. }) => {
                assert_eq!(credentials.access_token, "tok-fresh");
            }
            other => panic!("expected fresh credential after serialized logout, got {other:?}"),
        }

        cred_store.set_next_delete_error(EngineError::new(
            ErrorCode::StorageFailure,
            "keychain locked",
        ));
        assert_eq!(
            engine.logout(&pid).await.unwrap_err().code,
            ErrorCode::StorageFailure
        );
    });
}

#[test]
fn dropping_engine_cancels_active_flows_and_closes_global_subscribers() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let provider = FakeOAuthProvider::new("synth-drop", vec![OAuthMethod::BrowserPkce]);
        let (entered_tx, entered_rx) = oneshot::channel();
        let (cancelled_tx, cancelled_rx) = oneshot::channel();
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/drop",
            None,
            WaitBehavior::ObserveCancel {
                entered: Some(entered_tx),
                cancelled: Some(cancelled_tx),
            },
        ))));

        let engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_credential_store(cred_store)
            .with_oauth_provider(provider)
            .with_connection(connection_profile("conn-synth-drop", Some("synth-drop")))
            .build()
            .unwrap();
        let pid = ProviderId::parse("synth-drop").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();
        engine.start_auth_flow(&pid, None).await.unwrap();
        entered_rx.await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));

        drop(engine);

        tokio::time::timeout(Duration::from_secs(5), cancelled_rx)
            .await
            .expect("dropping engine did not cancel active auth flow")
            .unwrap();
        let ended = next_event(&mut stream).await;
        assert!(ended.is_none());
    });
}

#[test]
fn sequential_flows_preserve_strict_started_terminal_ordering() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let provider = FakeOAuthProvider::new("synth-seq", vec![OAuthMethod::BrowserPkce]);
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/seq-1",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-1"),
                Some(sample_identity("1@example.test")),
            ))),
        ))));
        let (wait2_entered_tx, wait2_entered_rx) = oneshot::channel();
        let (_wait2_release_tx, wait2_release_rx) = oneshot::channel();
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/seq-2",
            None,
            WaitBehavior::Gated {
                entered: Some(wait2_entered_tx),
                release: wait2_release_rx,
            },
        ))));
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/seq-3",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-3"),
                Some(sample_identity("3@example.test")),
            ))),
        ))));

        let engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_credential_store(cred_store)
            .with_oauth_provider(provider)
            .with_connection(connection_profile("conn-synth-seq", Some("synth-seq")))
            .build()
            .unwrap();
        let pid = ProviderId::parse("synth-seq").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();

        engine.start_auth_flow(&pid, None).await.unwrap();
        let e1 = next_envelope(&mut stream).await;
        let e2 = next_envelope(&mut stream).await;

        engine.start_auth_flow(&pid, None).await.unwrap();
        wait2_entered_rx.await.unwrap();
        let e3 = next_envelope(&mut stream).await;
        engine.cancel_auth_flow(&pid).await.unwrap();
        let e4 = next_envelope(&mut stream).await;

        engine.start_auth_flow(&pid, None).await.unwrap();
        let e5 = next_envelope(&mut stream).await;
        let e6 = next_envelope(&mut stream).await;

        let seqs: Vec<u64> = [&e1, &e2, &e3, &e4, &e5, &e6]
            .iter()
            .map(|e| e.seq)
            .collect();
        assert_eq!(seqs, vec![1, 2, 3, 4, 5, 6]);
        assert!(matches!(
            e1.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        assert!(matches!(
            e2.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        assert!(matches!(
            e3.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        assert!(matches!(
            e4.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Cancelled { .. })
        ));
        assert!(matches!(
            e5.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));
        assert!(matches!(
            e6.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
    });
}

#[test]
fn cancel_during_persisting_waits_for_in_flight_set_and_completes() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let provider = FakeOAuthProvider::new("synth-persist", vec![OAuthMethod::BrowserPkce]);
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/persist",
            None,
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-persist"),
                Some(sample_identity("persist@example.test")),
            ))),
        ))));

        let engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
            .with_oauth_provider(provider)
            .with_connection(connection_profile(
                "conn-synth-persist",
                Some("synth-persist"),
            ))
            .build()
            .unwrap();
        let pid = ProviderId::parse("synth-persist").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();

        let (set_entered_rx, set_release_tx) = cred_store.queue_set_gate();
        engine.start_auth_flow(&pid, None).await.unwrap();
        set_entered_rx.await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })
        ));

        let mut cancel_fut = pin!(engine.cancel_auth_flow(&pid));
        assert!(poll_once(cancel_fut.as_mut()).await.is_pending());

        set_release_tx.send(Ok(())).unwrap();
        cancel_fut.await.unwrap();
        assert!(matches!(
            next_envelope(&mut stream).await.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));
        assert!(cred_store.get_sync("oauth:synth-persist").is_some());
    });
}

#[test]
fn global_observer_restarts_worker_across_tokio_runtimes() {
    let cred_store = Arc::new(InMemoryCredentialStore::default());
    let provider = FakeOAuthProvider::new("synth-rt", vec![OAuthMethod::BrowserPkce]);
    provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
        "https://auth.example.test/rt-1",
        None,
        WaitBehavior::Immediate(Ok((
            sample_credentials("tok-rt-1"),
            Some(sample_identity("rt1@example.test")),
        ))),
    ))));
    provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
        "https://auth.example.test/rt-2",
        None,
        WaitBehavior::Immediate(Ok((
            sample_credentials("tok-rt-2"),
            Some(sample_identity("rt2@example.test")),
        ))),
    ))));

    let (observer, mut observed_rx) = RecordingObserver::new();
    let engine = EngineBuilder::new(Arc::new(StubSessionStore))
        .with_credential_store(cred_store)
        .with_oauth_provider(provider)
        .with_connection(connection_profile("conn-synth-rt", Some("synth-rt")))
        .with_observer(Arc::new(observer))
        .build()
        .unwrap();
    let pid = ProviderId::parse("synth-rt").unwrap();

    block_on(async {
        let mut stream = engine.subscribe(None).await.unwrap();
        engine.start_auth_flow(&pid, None).await.unwrap();
        let e1 = next_envelope(&mut stream).await;
        let e2 = next_envelope(&mut stream).await;
        let o1 = tokio::time::timeout(Duration::from_secs(5), observed_rx.recv())
            .await
            .expect("observer missed event 1 on first runtime")
            .unwrap();
        let o2 = tokio::time::timeout(Duration::from_secs(5), observed_rx.recv())
            .await
            .expect("observer missed event 2 on first runtime")
            .unwrap();
        assert_eq!(o1, e1);
        assert_eq!(o2, e2);
    });

    block_on(async {
        let mut stream = engine.subscribe(Some(2)).await.unwrap();
        engine.start_auth_flow(&pid, None).await.unwrap();
        let e3 = next_envelope(&mut stream).await;
        let e4 = next_envelope(&mut stream).await;
        assert_eq!(e3.seq, 3);
        assert_eq!(e4.seq, 4);
        let o3 = tokio::time::timeout(Duration::from_secs(5), observed_rx.recv())
            .await
            .expect("observer worker did not restart on second runtime for event 3")
            .unwrap();
        let o4 = tokio::time::timeout(Duration::from_secs(5), observed_rx.recv())
            .await
            .expect("observer worker did not restart on second runtime for event 4")
            .unwrap();
        assert_eq!(o3, e3);
        assert_eq!(o4, e4);
    });
}

#[test]
fn provider_id_with_delimiters_uses_escaped_credential_key_without_collision() {
    block_on(async {
        let cred_store = Arc::new(InMemoryCredentialStore::default());
        let unrelated_key = "oauth:tenant:a%25b";
        let unrelated_cred = Credential::OAuth {
            credentials: sample_credentials("tok-unrelated"),
            identity: None,
        };
        cred_store.put_sync(unrelated_key, unrelated_cred.clone());

        let provider = FakeOAuthProvider::new("tenant:a%b", vec![OAuthMethod::DeviceCode]);
        provider.queue_start(StartBehavior::Immediate(Ok(sample_handle(
            "https://auth.example.test/delim",
            Some("SECRET-999"),
            WaitBehavior::Immediate(Ok((
                sample_credentials("tok-delim"),
                Some(sample_identity("delim@example.test")),
            ))),
        ))));

        let (observer, mut observed_rx) = RecordingObserver::new();
        let engine = EngineBuilder::new(Arc::new(StubSessionStore))
            .with_credential_store(Arc::clone(&cred_store) as Arc<dyn CredentialStore>)
            .with_oauth_provider(provider)
            .with_connection(connection_profile("conn-delim", Some("tenant:a%b")))
            .with_observer(Arc::new(observer))
            .build()
            .unwrap();

        let pid = ProviderId::parse("tenant:a%b").unwrap();
        let mut stream = engine.subscribe(None).await.unwrap();
        let started = engine.start_auth_flow(&pid, None).await.unwrap();
        assert_eq!(started.user_code.as_deref(), Some("SECRET-999"));

        let e1 = next_envelope(&mut stream).await;
        let e2 = next_envelope(&mut stream).await;
        assert_eq!(
            e1.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Started {
                provider_id: pid.clone(),
            })
        );
        assert!(matches!(
            e2.event,
            EngineEvent::AuthFlow(AuthFlowEvent::Completed { .. })
        ));

        let o1 = tokio::time::timeout(Duration::from_secs(5), observed_rx.recv())
            .await
            .expect("observer missed started event")
            .unwrap();
        let o1_json = serde_json::to_string(&o1).unwrap();
        assert!(!o1_json.contains("SECRET-999"));
        assert!(!o1_json.contains("https://auth.example.test/delim"));

        assert_eq!(
            cred_store.get_sync("oauth:tenant%3Aa%25b"),
            Some(Credential::OAuth {
                credentials: sample_credentials("tok-delim"),
                identity: Some(sample_identity("delim@example.test")),
            })
        );
        assert_eq!(
            cred_store.get_sync(unrelated_key),
            Some(unrelated_cred.clone())
        );

        engine.logout(&pid).await.unwrap();
        assert_eq!(cred_store.get_sync("oauth:tenant%3Aa%25b"), None);
        assert_eq!(cred_store.get_sync(unrelated_key), Some(unrelated_cred));
    });
}
