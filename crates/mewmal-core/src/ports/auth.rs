use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::error::Result;
use crate::id::ProviderId;
use crate::ports::catalog::CatalogModel;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OAuthMethod {
    BrowserPkce,
    DeviceCode,
    Custom(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthHeader {
    pub name: String,
    pub value: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AuthIdentity {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OAuthCredentials {
    pub access_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Credential {
    ApiKey {
        api_key: String,
    },
    EnvKey {
        env_var: String,
    },
    OAuth {
        credentials: OAuthCredentials,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        identity: Option<AuthIdentity>,
    },
    None,
}

#[async_trait]
pub trait OAuthFlowHandle: Send + Sync {
    fn auth_url(&self) -> &str;

    fn user_code(&self) -> Option<&str>;

    async fn wait_for_completion(
        &mut self,
        cancel: CancellationToken,
    ) -> Result<(OAuthCredentials, Option<AuthIdentity>)>;
}

#[async_trait]
pub trait OAuthProvider: Send + Sync {
    fn id(&self) -> &ProviderId;

    fn display_name(&self) -> &str;

    fn supported_methods(&self) -> &[OAuthMethod];

    async fn start_flow(
        &self,
        method: OAuthMethod,
        cancel: CancellationToken,
    ) -> Result<Box<dyn OAuthFlowHandle>>;

    async fn refresh(
        &self,
        current: &OAuthCredentials,
        cancel: CancellationToken,
    ) -> Result<OAuthCredentials>;

    fn auth_headers(&self, credentials: &OAuthCredentials) -> Result<Vec<AuthHeader>>;

    async fn fetch_identity(
        &self,
        credentials: &OAuthCredentials,
        cancel: CancellationToken,
    ) -> Result<Option<AuthIdentity>>;

    async fn discover_models(
        &self,
        credentials: &OAuthCredentials,
        cancel: CancellationToken,
    ) -> Result<Option<Vec<CatalogModel>>>;
}

#[async_trait]
pub trait CredentialStore: Send + Sync {
    async fn get(&self, key: &str) -> Result<Option<Credential>>;

    async fn set(&self, key: &str, credential: &Credential) -> Result<()>;

    async fn delete(&self, key: &str) -> Result<bool>;

    async fn list_keys(&self) -> Result<Vec<String>>;
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn oauth_credentials_preserve_opaque_provider_metadata() {
        let mut metadata = Map::new();
        metadata.insert("tenant_id".into(), json!("tenant-123"));
        metadata.insert("scopes".into(), json!(["read", "write"]));

        let credential = Credential::OAuth {
            credentials: OAuthCredentials {
                access_token: "access-token".into(),
                refresh_token: Some("refresh-token".into()),
                expires_at_secs: Some(1_900_000_000),
                metadata,
            },
            identity: Some(AuthIdentity {
                subject: Some("sub-1".into()),
                email: Some("user@example.test".into()),
                plan: Some("tier-a".into()),
                extra: Map::new(),
            }),
        };

        let encoded = serde_json::to_string(&credential).unwrap();
        let decoded: Credential = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, credential);
    }
}
