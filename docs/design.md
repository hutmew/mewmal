# Mewmal Design

Mewmal は、ツール実行・セッション永続化・マルチ LLM API 通信を備えた軽量なヘッドレス AI エージェントエンジンです。UI やクライアント形態を固定せず、Rust のインプロセス API を唯一の正本として、JSON-RPC・gRPC・HTTP+SSE・ACP などの薄いアダプタ経由で任意のクライアントから利用できます。

---

## 1. 設計思想

1. **モデルの判断力を活かす**: 役割・ツール仕様・環境情報を明確に伝え、作業計画や手順をハーネス側で過剰に規定しない。
2. **正本を 1 つに絞る**: エージェントループ・状態機械・データモデルは Rust インプロセス API に集約し、外部プロトコルはすべて薄い変換層とする。
3. **公式機能も同じ拡張境界で実装する**: 組み込みツール・承認方式・API アダプタ・OAuth プロバイダー・永続化・Subagent などの公式機能も、外部拡張と同一の Trait 境界（Ports）に従って実装する。
4. **表示と実行を分離する**: コアエンジンは UI 状態や表示言語（i18n）を持たず、型付きイベントと構造化エラーのみを返す。表示・翻訳・入力編集 UI はクライアント責務とする。
5. **承認と隔離を独立させる**: ツール実行の承認ポリシーと、ファイル・コマンドの実行環境（ホスト直実行／将来のサンドボックス・コンテナ実行）を別々の境界として分離する。

---

## 2. レイヤー構成とトランスポート

```text
[クライアント向けアダプタ層（薄い変換層）]
  ├─ JSON-RPC 2.0   stdio / Unix Domain Socket / WebSocket
  ├─ gRPC           Protobuf / HTTP2（必要に応じて gRPC-Web）
  ├─ HTTP + SSE     セッションイベント購読 + POST 操作応答 / ワンショット実行
  └─ ACP            既存エディタ向け JSON-RPC over stdio
          │
          ▼  すべて同一の正本 API を呼び出す
[正本：Rust In-process コアエンジン]
  ├─ mewmal-core    ドメイン型・構造化エラー・Event/Interaction 契約・全 Trait（I/O ゼロ）
  └─ mewmal-engine  エージェントループ・ターン/Steer/中断/Rewind/Compaction・複数セッション基盤
          │
          ▼  Ports（Trait 境界）経由で外部注入・公式モジュール接続
[公式モジュール / 外部実装]
  ├─ 永続化・認証   SessionStore (JSONL+ロック / InMemory), CredentialStore, OAuthProvider
  ├─ LLM・カタログ  ApiAdapter (Responses / ChatCompletions / Anthropic / Gemini), ModelCatalogSource
  ├─ 実行・ツール   ExecutionEnvironment (Host / 将来 Sandbox), ToolProvider (FS / Bash / Web / MCP / AskUser)
  └─ 協調・補助     ApprovalPolicy (Manual / Always / Rule / Jev 等), CompactionStrategy, InstructionProvider, SessionObserver, Subagents
```

---

## 3. ワークスペース構成

依存の最小化と責務境界を保つため、クレートを以下の層で段階的に構成します。

| クレート | 責務 | 主な依存境界 |
| --- | --- | --- |
| `crates/mewmal-core` | 純粋ドメイン型、構造化エラー、クライアント契約、全拡張 Trait（Ports） | I/O・HTTP・UI・i18n ゼロ |
| `crates/mewmal-engine` | `Engine` / `SessionHandle` 実装、エージェントループ、状態機械、イベント配信 | `mewmal-core`, `tokio` |
| `crates/mewmal-store` | JSONL + ファイルロック `SessionStore`（既定 `~/.mewmal`、パス注入可）、0600 `CredentialStore`、`InMemory` 実装 | `mewmal-core` |
| `crates/mewmal-llm` | 各 LLM API 形式の `ApiAdapter`、SSE パーサ、リトライ・タイムアウト | `mewmal-core`, `reqwest` |
| `crates/mewmal-auth` | ベンダー非依存 OAuth ランタイム、公式 `OAuthProvider`（OpenAI Codex / xAI Grok 等）、API キー解決 | `mewmal-core`, `reqwest` |
| `crates/mewmal-catalog` | `ModelCatalogSource`（同梱・リモート・ユーザー上書き・ローカルモデル取得） | `mewmal-core` |
| `crates/mewmal-tools` | `ExecutionEnvironment`（Host 既定）と公式 `ToolProvider`（Read / Write / Edit / Bash+背景管理 / Web / AskUser） | `mewmal-core` |
| `crates/mewmal-mcp` | `rmcp` ベースの MCP クライアント `ToolProvider` | `mewmal-core`, `rmcp` |
| `crates/mewmal-subagents` | `Engine` の複数セッション基盤 + `ToolProvider` による公式 Subagent モジュール | `mewmal-core` |
| `crates/mewmal-approval-jev` | 任意モジュール：Jev ベースの自動承認 `ApprovalPolicy` | `mewmal-core` |
| `crates/adapters/mewmal-rpc` | JSON-RPC 2.0 アダプタ（stdio / UDS / WebSocket） | `mewmal-core` |
| `crates/adapters/mewmal-grpc` | gRPC（Protobuf）アダプタ | `mewmal-core`, `tonic` |
| `crates/adapters/mewmal-http` | HTTP + SSE アダプタ（イベント購読・ワンショット実行） | `mewmal-core` |
| `crates/adapters/mewmal-acp` | ACP（Agent Client Protocol）アダプタ | `mewmal-core` |
| `apps/mewmal` | プリセット組み立て、デーモン／stdio／ワンショット起動バイナリ | 上記各クレート |

---

## 4. コアドメインモデル（`mewmal-core`）

### 4.1 識別子

ID 取り違えをコンパイル時に防ぐため、識別子はすべて独立した newtype とします。

- UUID ベース: `SessionId`, `TurnId`, `InteractionId`, `CompactionId`（UUID v7）
- 文字列ベース（空文字・空白のみを検証で拒否）: `ProviderId`, `ConnectionId`, `ModelId`, `CallId`, `ExecutionId`, `QuestionId`, `OptionId`

### 4.2 コンテンツと共通履歴

- 会話状態はエンジン側が所有し、サーバー側履歴 ID への依存を必須にしません。
- マルチモーダル要素は `ContentPart`（`Text` / `Image` / `File`）で表します。画像は破損や欠落時に元レコードを破壊せず `ImageAvailability::Unavailable` として識別できるようにします。
- セッション履歴は API 非依存の `Record` 列として永続化します。
  - `Session`, `Config`, `Selection`, `Instructions`, `User`, `Assistant`, `Tool`, `Process`, `Shell`, `Approval`, `Compaction`, `UsageArchive`, `Rewind`, `Extension`
- `read_only` と `system_prompt` は `Record::Config` として永続化し、`resume_session` で復元するとともに `SessionSnapshot` にも公開します（再起動後に権限境界やシステムプロンプトが暗黙に既定値へ戻ることを防ぎます）。`rewind` は会話履歴のみを巻き戻して現在のライブ設定（`read_only` / `system_prompt` / `selection`）を維持し、再起動後も一致するよう必要時のみ設定レコードを補います。`fork_session` は子セッションの初期値として `source.read_only || config.read_only` を採用し、`system_prompt` / `selection` は未指定時に親から引き継ぎます（fork 後の変更は子セッションの `configure` で行います）。
- `AssistantResponse` は表示・共通処理用の `AssistantPart`（本文・公開思考要約・ツール呼び出し・不透明項目）と、項目単位の `ProviderState { format, data }` を分離して保持します。署名付き thinking や暗号化 reasoning は内容を改変せず保持し、再送可否は各 `ApiAdapter` が判定します。
- 手動 Shell 実行は `ShellExecution { include_in_context, .. }` として記録し、`include_in_context == false` の記録はモデル入力・圧縮・子セッション引き継ぎの投影から除外します。

### 4.3 モデル能力・料金・リクエストオプション

- `ApiFormat`: `Responses`, `CodexResponses`, `ChatCompletions`, `AnthropicMessages`, `GeminiInteractions`。接続の `auto_api_format` が無効な場合は接続側の形式に固定し、有効な場合のみモデル側の形式を採用します。
- `ModelCapabilities`: コンテキスト上限、出力上限、画像入力対応（`Supported` / `Unsupported` / `Unknown` の三態）、推論指定方式（`ReasoningMethod::Effort` / `Budget`）、ツール呼び出し可否。
- `ModelCost`: `TokenFixed`（単一レート）、`TokenStep`（入力トークン閾値ごとの段階レート）、`Variable`、`SubscriptionOnly`。単価不明時は `None` を維持し `0.0` に丸めません。
- `RequestOptions`: `effort`, `service_tier: Option<String>`, `provider_options: Map<String, Value>`。特定ベンダーのプラン名や速度モードをコアの enum にハードコードせず、アダプタ層で解決します。

### 4.4 構造化エラー

コアは表示用翻訳文字列を持たず、`EngineError` を返します。

```text
EngineError {
  code: ErrorCode,            // 機械可読な分類コード
  retryable: bool,            // 呼び出し側・リトライ層が再試行可能か
  message: String,            // 開発者向けの既定英語メッセージ
  details: Map<String, Value> // パス・ステータス・上限値などの構造化詳細
}
```

---

## 5. クライアント契約

### 5.1 Snapshot + 連番 Event ストリーム

- すべての状態通知は `EventEnvelope { seq, timestamp_ms, session_id, event }` としてアクティブなランタイム単位で単調増加する `seq` 付きで発行します。セッション外（エンジン全体）の通知（`EngineEvent::AuthFlow` 等）は `session_id: None` とし、`Engine::subscribe(after_seq)` から同一の有界リプレイ・ライブ購読モデルで配信します。
- セッションストリームではクライアントは `SessionHandle::snapshot()` で現在状態を取得し、`SessionHandle::subscribe(after_seq)` で指定番号以降のイベントを購読できます。これにより途中参加、再接続、複数クライアント同時接続、ワンショット完走ストリームを同一モデルで扱えます。
- リプレイバッファおよびライブ購読キューは有界（`event_buffer_capacity`）とします。消費が追いつかずライブキューが満杯になった購読者はエンジンを止めずに切断し、再接続時の `subscribe(after_seq)` で現在 `seq` を超えるカーソル、または次に要求するイベント `after_seq + 1` が既にバッファから破棄されているカーソルを指定した場合は `ErrorCode::InvalidState` を返却します（例: 保持中の最古イベントが `seq = 3` なら `after_seq = 2` は有効で `seq = 3` から再生）。
  - セッションストリームでは `InvalidState` 時に `SessionHandle::snapshot()` で現在状態と基準 `seq` を再同期します（セッション閉鎖やエンジン再起動後の新しいランタイムへ再接続する際も旧 `after_seq` を使い回さず `snapshot()` を取り直します）。
  - エンジン全体ストリーム（`Engine::subscribe`）にはスナップショットが存在せず、`Engine::subscribe(None)` はリプレイバッファに残存しているイベントの再送と以降のライブ配信のみを行います。バッファから破棄されたイベントに起因する状態欠損は `Engine::subscribe(None)` では復元できないため、保持イベント再生と欠落状態の再同期（`CredentialStore` 等からの状態確認）は別責務として扱います。

### 5.2 統一された双方向インタラクション（`Interaction`）

エンジンがクライアント／人間の応答を待つ処理はすべて `InteractionRequest` / `InteractionResponse` に統一します。

- `ToolApproval`: ツール呼び出し情報と承認用プレビュー（コマンド・作業ディレクトリ・差分等）を提示し、`Approve` / `Deny { reason }` を受け取る。
- `AskUser`: 構造化された設問（単一選択・複数選択・自由記述）を提示し、設問 ID・候補 ID に紐づいた回答・タイムアウト・キャンセルを受け取る。
- `Custom`: 拡張モジュールや将来のクライアント連携向けの汎用対話枠。

双方向トランスポート（In-process / WebSocket / gRPC / ACP）は同一接続内で往復させ、HTTP+SSE では `InteractionRequested` イベント通知と `POST` による `reply_interaction` で完結させます。ツール実行中（`Tool::execute`）は `ToolExecutionSink` の型付きメソッド（`ask_user` / `request_custom`）経由でのみ `AskUser` / `Custom` を発行でき（`ToolApproval` は公開しない）、入力検証（`AskUserPrompt::validate`、非空 `name`）を通過した要求だけを登録します。ターン継続中にツール側の待機破棄やバッチ失敗に伴う中断が発生した場合は、保留中エントリを削除して `EngineEvent::InteractionCancelled { id }` を発行し、`snapshot().pending_interactions` とイベントストリームの整合を保ちます。

### 5.3 セッション操作（`Engine` / `SessionHandle`）

- `Engine`: エンジン全体イベントの購読（`subscribe`）、セッションの作成・再開・一覧・`fork`・取得・クローズ（`close_session` はアクティブプロセスの終了待機上限 5 秒のタイムアウトや `kill` / `flush` 失敗時に構造化エラーを返す）、OAuth フローの開始・キャンセルおよびログアウト。
  - `start_auth_flow` は `OAuthProvider::start_flow` 完了時に `AuthFlowStart { provider_id, auth_url, user_code }` を呼び出し元へ同期返却しつつ、グローバルイベントストリームへは認可 URL やデバイスコードを含まない `AuthFlowEvent::Started { provider_id }` を発行し、バックグラウンド完了時に `Completed` / `Failed` / `Cancelled` のいずれか 1 件を発行する（ただし `DefaultEngine` 破棄時はチャネル閉鎖後に実行中フローを中断するため、購読者へは終端イベントではなくストリーム終了（EOF）が届く）。`method` 未指定時は `supported_methods()` の先頭を採用し、未対応メソッドは `UnsupportedCapability`、同一プロバイダーの重複開始は `Conflict` で拒否する。
  - 取得した OAuth 資格情報は `CredentialStore` のキー `oauth:{encoded_provider_id}` へ `Credential::OAuth { credentials, identity }` として永続化する。キーの各セグメントは 1 パスの単射エスケープ（`%` → `%25`、`:` → `%3A`、その他はそのまま保持、長さ短縮なし）を施すことで、`ProviderId` が `:` や `%` を含んでも将来の同一プロバイダー複数アカウント用キー `oauth:{encoded_provider_id}:{encoded_connection_id}` と衝突せず可逆に分解できる設計とする。`wait_for_completion` が `identity: None` を返した場合は `fetch_identity` をベストエフォートで試行し、失敗時は `EngineEvent::Warning` を出して保存を続行する。登録された各 `OAuthProvider` は `EngineBuilder::build()` 時点で `profile.provider_id == Some(provider.id())` に一致する `ConnectionProfile` がちょうど 1 件存在することを検証し（0 件または複数一致は `InvalidConfiguration`）、解決済みの `ProviderId -> ConnectionId` を構築時に確定させることで `AuthFlowEvent::Completed.connection_id` が常に実在する有効な `ConnectionId` であることを保証する。
  - `cancel_auth_flow` は実行中フローを中断してハンドル解放および完了まで待機する（未実行時は `NotFound`）。`start_flow` 待機中の中断は `start_auth_flow` へ `Cancelled` を返してイベントを発行せず、`CredentialStore::set` 開始後の中断は永続化の完了を待ってから終了（`Completed` または `Failed`）する。`logout` は `CredentialStore` が構成されていれば未登録プロバイダーに対しても冪等に動作し、同一プロバイダーの実行中フローを中断・待機し新規開始と直列化した上で `CredentialStore::delete("oauth:{encoded_provider_id}")` を実行する。
- `SessionHandle`: `snapshot`, `subscribe`, `submit_turn`, `steer`, `interrupt`, `reply_interaction`, `rewind`, `compact`, `configure`, `exec_shell`（`SessionConfig.read_only == true` では新規起動を `PermissionDenied` で拒否し、起動済みプロセスは停止しない）, `list_processes`, `stop_process`。
  - 1 ターン内の自律ステップ上限は `EngineConfig.max_turn_steps`（`Option<usize>`）で設定する。既定の `None` は無制限とし、`Some(0)` は `InvalidConfiguration` で拒否する。自律ステップ数には初回リクエストも含め（`steer` を適用したステップは数えない）、`Some(n)` を指定した場合はツール実行後に自律ステップ数が `n` 回に達しており未適用の `steer` がなければ、ツール結果をモデルへ渡さず `InvalidState` で失敗終了する。

---

## 6. 拡張境界（Ports）

公式モジュールおよび外部拡張は、以下の Trait を実装してエンジンへ注入します。

| Port Trait | 責務 | 設計上のポイント |
| --- | --- | --- |
| `ExecutionEnvironment` | FS 操作（読取・書込・一覧・メタデータ）とコマンド実行・出力ストリーム・プロセス停止 | エンジン本体（認証・セッション永続化）とワークスペース実行を分離。既定はホスト実行とし、将来のサンドボックス・コンテナ・リモート実行へ差し替え可能にする。`CommandHandle::kill` はプロセスの終了を確認するまで待機して `Ok(())` を返す（終了を確認できない場合はエラーを返す）契約とし、`CommandHandle::wait` は `kill` 失敗を跨いで再呼び出ししても同一プロセスの終了を観測できるキャンセル安全な契約とする。`wait` がエラーを返した場合は（セッションクローズ中を除き）プロセス状態を `Unknown` として `Warning` を通知しつつ監視を継続し、`retryable: true` のエラーは指数バックオフ付きで再観測して終了を確定させる（非リトライエラー時は `wait` 再呼び出しを止め、設定済みタイムアウト・`stop_process`・`close_session` による終了を待つ）。手動 Shell の監視タスクがパニック等で異常終了した場合は（セッションクローズ中を除き）アクティブプロセスから除外し、`finished_at_ms: Some(_)` を伴う終端の `ProcessStatus::Unknown` と `EngineEvent::Warning`（`ErrorCode::Internal`）を通知して、`wait` エラー監視継続中（`finished_at_ms: None`）と区別する |
| `Tool` / `ToolProvider` | スキーマ定義、動的 `instructions`、引数検証と承認プレビュー生成（`prepare`）、排他ロックキー返却、実行（`execute`） | Built-in（FS / Bash / Web / AskUser）、MCP、Subagent、クライアント側カスタムツールを同一配列で扱う。`Tool::prepare` は渡された `ToolCall.id` と `ToolCall.name` を保持する契約とし、いずれかを改変した場合は実行せず元の識別子で失敗ツール結果（`ProtocolError`）を返す。`Tool::execute` には `ToolExecutionSink` を渡し、出力チャンク配信（`emit_output`）に加えて `ask_user` / `request_custom` のみを世代・バッチキャンセルに紐づけて提供する（`ToolContext` には対話口を持たせず `prepare` 以前からの発行を型で防ぐ） |
| `ApprovalPolicy` | ツール呼び出しに対する `Allow` / `Deny` / `AskInteraction` 判定 | Manual・AlwaysApprove・AlwaysDeny・ルールベース・Jev 自動判定を差し替え可能にする。`ApprovalContext` はバッチ単位で不変共有された `history: Arc<[Record]>` と `project_instructions: Arc<str>` を渡し、呼び出し件数に応じた履歴の深い複製を行わない |
| `ApiAdapter` | `PreparedRequest` から各 LLM API へのリクエスト変換、SSE 復元、usage 正規化、不透明 `ProviderState` の再送判定 | API 形式追加時にコアの会話ループ・永続化・UI アダプタを変更しない。1 つの完了応答（`ResponseStatus::Completed`）に含まれる `ToolCall.id` は応答内で一意である契約とし、重複 ID はエンジンが `ProtocolError` の失敗試行として拒否する |
| `OAuthProvider` | OAuth フロー開始・交換・ポーリング・更新・HTTP 認証適用・任意のモデル一覧/アカウント情報取得 | コアに特定ベンダー型を持たせない。認証レコードは共通トークン＋不透明 `metadata` とする。エンジン本体はクライアント起点の OAuth フロー開始・中断・ログアウトと資格情報保存／削除を担い、LLM 呼び出し時の自動 `refresh`（single-flight 直列化）と `auth_headers` 解決は `mewmal-auth` の共有認証ランタイム層へ分離する |
| `CredentialStore` | API キー・OAuth 資格情報の永続化と更新ロック | 既定は `0600` ファイル（パス注入可）とし、Keychain や外部シークレット管理へ差し替え可能。OAuth 資格情報の既定キーは 1 パス単射エスケープ（`%` → `%25`、`:` → `%3A`）を用いた `oauth:{encoded_provider_id}` とする |
| `SessionStore` / `SessionWriter` | セッションの作成・排他ロック・追記・原子的置換（Rewind）・メタデータ管理・一覧取得 | 既定は JSONL（`~/.mewmal` 既定・ルートパス注入可）。テスト・ワンショット用の `InMemory` や DB 実装へ差し替え可能。`SessionStore::create(header, initial_records, metadata)` は先頭の `Record::Session(header)`・後続の初期レコード列・初期メタデータを原子的に永続化して排他ロック付き `SessionWriter` を返す契約とし、エラー時は `open` / `list` から見える未完了セッションを残さない。`SessionWriter::append` が成功（`Ok(())`）を返した時点でレコードは再起動後も復元可能（永続化済み）である契約とし、エラーを返したときは可視レコードを残さない原子契約（エンジンはエラーを未コミット扱い）とする。`SessionWriter` は生存期間中セッションの排他ロックを保持し `Drop` で解放する契約とし、`Engine::close_session` は `flush()` 後に `SessionWriter` を破棄してから完了する（呼び出し側に `SessionHandle` クローンが残っていても排他ロックを持ち越さない） |
| `ModelCatalogSource` | モデル定義・能力・料金メタデータの供給 | 同梱・リモート配信・ユーザー上書き・ローカル実行時取得を合成可能にする |
| `InstructionProvider` | グローバル／ワークスペース／パス発見時の指示テキスト供給 | `AGENTS.md` / `CLAUDE.md` や `@path` 展開を差し替え可能にする |
| `CompactionStrategy` | コンテキスト要約の実行計画・要約生成（1 段階／2 段階背景／カスタム） | `plan` は履歴・推定トークン数・モデル上限 `context_limit: Option<u64>`（能力不明または 0 のときは `None`）から `CompactionBoundary` を返し、`compact` には全履歴から直前の有効要約を引き継いだ `..boundary.covered_record_count` のモデル可視投影（`include_in_context == false` の Shell・監査・失敗試行を除外し、`Record::Tool`・`Record::Process` 欠落時の拒否 `Approval` は `ToolStatus::Denied` の `Record::Tool` として実体化）と `EngineConfig.max_summary_tokens`（既定 30,000）を渡す。非空要約・境界単調増加・範囲内・ツール呼び出し/結果（欠落時の拒否 `Approval` を含む）の分断禁止・`fingerprint`・世代一致の検証と採用（`CompactionAttempt` / `Compaction` 追記）、および `CompactNow` 待機中の背景失敗時の同期一回要約フォールバックはコアが担う |
| `SessionObserver` | `EventEnvelope` を非同期購読する補助処理 | セッションタイトル自動生成や外部監査ログをコアループから分離する。セッションイベントおよびエンジン全体イベント（`session_id: None`）を有界キューへ非ブロッキング投入し、キュー満杯時はコアループを止めずに欠落させるベストエフォート配信とする |

---

## 7. コア不変条件

実装とテストは、以下の不変条件を常に維持することを保証します。

1. **ツール実行の安全性**: モデル応答が完了するまで副作用を伴うツールを実行しない。同一バッチ内で `prepare` が確定した `ResourceLock`（例: 正規化済み絶対ファイルパス）が重複する呼び出しは、承認評価自体は並列に進めつつ、ロック取得と `Tool::execute` はモデルの呼び出し順に厳密に直列化する（先行呼び出しが終了・拒否・失敗して永続化を完了してから後続を実行する）。複数セッションを跨ぐ同一 `ResourceLock` も直列化し、無関係な呼び出しは並列実行できる。複数 `ToolProvider` 間でツール名が衝突した場合は先勝ちとし、`EngineEvent::Warning` で通知する。
2. **承認と隔離の独立**: 実行環境がホストかサンドボックスかに応じて承認ポリシーを暗黙に変更しない。承認拒否はエラーツール結果としてモデルへ返し、ターン中断（`interrupt`）と区別する。承認済みの `ApprovalAudit` はツール実行開始前に永続化し、承認ポリシーの評価エラー時はフェイルクローズで拒否しつつエラー情報（`code` / `retryable` / `message`、および空でない場合は `details`）を `Record::Approval.evidence` のみに記録する。ポリシーの監査証拠および評価エラー詳細はモデル向け `ToolResult.metadata` へコピーしない（承認拒否の `ToolResult` は常に `metadata: None` とし、評価エラー時のモデル向け本文は固定文言 `"approval policy evaluation failed"` とする）。通常の拒否・孤立拒否監査からの合成投影・`fork` 時の実体化は同一の拒否 `ToolResult` 形式を生成し、ポリシー拒否時の空・空白理由は監査記録時点で `"tool execution denied"` へ正規化することで、ポリシー名が `"interaction"` の場合もユーザー対話拒否の既定文言 `"tool execution denied by user"` と混同しない。保存済みセッションの復元投影・圧縮入力・`fork` でも、`Record::Approval`（孤立拒否監査を含む）または旧形式の承認拒否 `metadata`（`code` を持たず `evidence` / `reason` を持つもの）で承認拒否と識別できる既存 `ToolResult` には同じ隔離・固定文言規則を適用し、元の監査証拠は `Record::Approval` 側のみに保持する。本変更以前に孤立拒否監査から `fork` 実体化され `Record::Approval` も `metadata` も持たない `ToolStatus::Denied`（`metadata: None`）は、`RECORD_FORMAT_VERSION = 1` の範囲では正当な `fork` 済み拒否理由と構造上区別できないため、正当な拒否理由を保持する方針として本文をそのまま残す。
3. **履歴の非破壊と整合性**: 圧縮（Compaction）は元レコードを削除せず境界レコードを追記する。巻き戻し（Rewind）確定時のみ原子的置換を行い、削除区間の消費量は `UsageArchive` として保全する。不透明な `ProviderState` は保存時に改変しない。
4. **コンテキスト投影の厳格さ**: `include_in_context == false` の手動 Shell 記録、失敗した生成試行、監査レコードおよびその `evidence`・評価エラー詳細を、通常会話のモデル入力・圧縮入力・子セッション引き継ぎへ混入させない（ただし前項 2 のとおり、`RECORD_FORMAT_VERSION = 1` で本変更以前に孤立拒否監査から `fork` 実体化され `Record::Approval` も `metadata` も持たない `ToolStatus::Denied` 履歴は正当な拒否理由と構造上区別できないため例外として本文をそのまま通す）。
5. **世代整合性**: 中断・巻き戻し・セッション切替前の世代に属する非同期結果（ストリーム差分・タイトル・背景圧縮・遅延ツール結果）を新しい状態へ適用しない。
6. **データ非依存の検証**: コアの正当性は特定のモデル名・料金表・プロバイダー一覧に依存しない。
