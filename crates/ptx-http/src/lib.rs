//! HTTP control plane. Admissions are independent of the lifecycle lock so a
//! draining server still answers health checks and existing streams can finish.
mod backend;
mod chat;
mod sampling;
mod stop;
pub use sampling::*;
pub use stop::*;
mod telemetry;
pub use backend::*;
use ptx_fsm::{Engine, EngineError};
pub use ptx_fsm::{EnginePhase, LoadedModelInfo, MemoryUsage, ModelFamily, Snapshot};
use ptx_kv::HostL2Cache;
pub use telemetry::{Ct211Telemetry, Telemetry};

use axum::{
    Json, Router,
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use socket2::{Domain, Protocol, Socket, Type};
use std::{
    io,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio::net::TcpListener;

pub fn bind(addr: SocketAddr) -> io::Result<TcpListener> {
    let socket = Socket::new(Domain::for_address(addr), Type::STREAM, Some(Protocol::TCP))?;
    socket.set_reuse_address(true)?;
    if addr.is_ipv4() {
        socket.set_freebind_v4(true)?;
    } else {
        socket.set_freebind_v6(true)?;
    }
    socket.set_nonblocking(true)?;
    socket.bind(&addr.into())?;
    socket.listen(1024)?;
    TcpListener::from_std(socket.into())
}

#[derive(Clone)]
pub struct ControlPlane {
    engine: Engine,
    backend: Arc<dyn InferenceBackend>,
    telemetry: Arc<dyn Telemetry>,
    lifecycle: Arc<tokio::sync::Mutex<()>>,
    l2: Arc<Mutex<HostL2Cache>>,
    counters: Arc<Counters>,
    sleep_ram_limit_mib: Option<u64>,
}

#[derive(Default)]
struct Counters {
    completed: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
}

impl Counters {
    fn record(&self, usage: Option<&TokenUsage>) {
        self.completed.fetch_add(1, Ordering::Relaxed);
        if let Some(usage) = usage {
            self.prompt_tokens
                .fetch_add(usage.prompt_tokens as u64, Ordering::Relaxed);
            self.completion_tokens
                .fetch_add(usage.completion_tokens as u64, Ordering::Relaxed);
        }
    }
}

impl ControlPlane {
    pub fn new(backend: impl InferenceBackend, telemetry: impl Telemetry) -> Self {
        Self {
            engine: Engine::default(),
            backend: Arc::new(backend),
            telemetry: Arc::new(telemetry),
            lifecycle: Arc::default(),
            l2: Arc::default(),
            counters: Arc::default(),
            sleep_ram_limit_mib: Some(ptx_fsm::SLEEP_RAM_MAX_MIB),
        }
    }
    pub fn with_l2(mut self, cache: Arc<Mutex<HostL2Cache>>) -> Self {
        self.l2 = cache;
        self
    }
    /// A deployment can tighten the hardware guard or disable sleep.
    pub fn with_sleep_policy(mut self, enabled: bool, max_ram_mib: u64) -> Self {
        self.sleep_ram_limit_mib =
            enabled.then_some(max_ram_mib.min(ptx_fsm::SLEEP_RAM_MAX_MIB));
        self
    }
    pub fn snapshot(&self) -> Snapshot {
        self.engine.snapshot()
    }
    /// Start a server with a model using the same serialized transition as
    /// POST /v1/engine/load. Readiness includes backend initialization.
    pub async fn load_model(&self, model: LoadedModelInfo) -> BackendResult<()> {
        self.clone()
            .execute(Operation::Load(model))
            .await
            .map(|_| ())
            .map_err(|err| err.1)
    }
    pub async fn serve(self, listener: TcpListener) -> io::Result<()> {
        axum::serve(listener, self.router()).await
    }
    pub fn router(self) -> Router {
        Router::new()
            .route("/health", get(health))
            .route("/metrics", get(metrics))
            .route("/is_sleeping", get(is_sleeping))
            .route("/sleep", post(sleep))
            .route("/wake_up", post(wake))
            .route("/v1/engine/state", get(state))
            .route("/v1/engine/load", post(load))
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(chat::chat_handler))
            .with_state(self)
    }

    /// A client disconnect must not abandon an accepted lifecycle operation
    /// halfway through VMM teardown. Reject competing transitions immediately.
    async fn execute(self, op: Operation) -> ApiResult<Json<Snapshot>> {
        let permit =
            self.lifecycle.clone().try_lock_owned().map_err(|_| {
                ApiError(StatusCode::CONFLICT, "engine transition in progress".into())
            })?;
        tokio::spawn(async move {
            let _permit = permit;
            let mut monitor = TransitionMonitor(Some(self.engine.clone()));
            let result = self.transition(op).await;
            monitor.0 = None;
            result.map(|()| Json(self.snapshot()))
        })
        .await
        .map_err(|_| ApiError::unavailable("engine task failed"))?
    }

    async fn transition(&self, op: Operation) -> ApiResult<()> {
        match op {
            Operation::Load(model) => {
                model.validate()?;
                if let Some(family) = self.backend.native_family()
                    && family != model.family
                {
                    return Err(ApiError::invalid(format!(
                        "this engine requires a {family:?} model"
                    )));
                }
                if self.snapshot().phase == EnginePhase::Ready {
                    self.engine.begin_drain("model replacement")?;
                    self.engine.wait_drained().await;
                }
                self.engine.begin_load("load requested")?;
                self.clear_l2()?;
                self.backend
                    .load(model.clone())
                    .await
                    .map_err(|e| self.fault(e))?;
                self.engine.finish_load(model)?;
            }
            Operation::Sleep => {
                let limit = self
                    .sleep_ram_limit_mib
                    .ok_or_else(|| ApiError::invalid("sleep mode disabled"))?;
                self.engine.begin_drain("level 1 sleep requested")?;
                self.engine.wait_drained().await;
                if self.snapshot().phase == EnginePhase::Faulted {
                    return Err(ApiError::unavailable("engine failed while draining"));
                }
                self.clear_l2()?;
                self.backend.sleep().await.map_err(|e| self.fault(e))?;
                // Never reuse a measurement from /state or before offload.
                let usage = self.telemetry.measure().await.map_err(|e| self.fault(e))?;
                if usage.ct211_ram_mib > limit {
                    return Err(self.fault(format!(
                        "sleep RAM usage {} MiB exceeds limit {limit} MiB",
                        usage.ct211_ram_mib
                    )));
                }
                self.engine.finish_sleep(Some(usage))?;
            }
            Operation::Wake => {
                self.engine.begin_wake()?;
                self.backend.wake_up().await.map_err(|e| self.fault(e))?;
                self.engine.finish_wake()?;
            }
        }
        Ok(())
    }
    fn clear_l2(&self) -> ApiResult<()> {
        self.l2
            .lock()
            .map_err(|_| self.fault("L2 cache lock poisoned".into()))?
            .evict_all_l2_for_sleep();
        Ok(())
    }
    fn fault(&self, message: String) -> ApiError {
        let _ = self.engine.fault(&message);
        ApiError::unavailable(message)
    }
}

enum Operation {
    Load(LoadedModelInfo),
    Sleep,
    Wake,
}

struct TransitionMonitor(Option<Engine>);
impl Drop for TransitionMonitor {
    fn drop(&mut self) {
        if let Some(engine) = &self.0 {
            let _ = engine.fault("engine operation aborted");
        }
    }
}

type ApiResult<T> = Result<T, ApiError>;
struct ApiError(StatusCode, String);
impl ApiError {
    fn unavailable(msg: impl Into<String>) -> Self {
        Self(StatusCode::SERVICE_UNAVAILABLE, msg.into())
    }
    fn invalid(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, msg.into())
    }
}
impl From<EngineError> for ApiError {
    fn from(err: EngineError) -> Self {
        let status = match err {
            EngineError::InvalidModel => StatusCode::BAD_REQUEST,
            EngineError::InvalidTransition(EnginePhase::Faulted, _) => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            EngineError::InvalidTransition(..) | EngineError::Busy(_) => StatusCode::CONFLICT,
            _ => StatusCode::SERVICE_UNAVAILABLE,
        };
        Self(status, err.to_string())
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.0.is_client_error() {
            "invalid_request_error"
        } else {
            "engine_error"
        };
        (
            self.0,
            Json(json!({"error":{"message":self.1,"type":kind,"code":self.0.as_u16()}})),
        )
            .into_response()
    }
}

async fn health(State(app): State<ControlPlane>) -> impl IntoResponse {
    let s = app.snapshot();
    let ready = s.phase == EnginePhase::Ready;
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({"ready":ready,"phase":s.phase,"epoch":s.epoch,"last_error":s.last_error})),
    )
}

// Scraping must stay responsive during load, decode and VMM operations.
// Read a single consistent snapshot without running a GPU query.
async fn metrics(State(app): State<ControlPlane>) -> impl IntoResponse {
    let s = app.snapshot();
    let body = format!(
        "# TYPE ptx_engine_ready gauge\nptx_engine_ready {}\n\
         # TYPE ptx_engine_sleeping gauge\nptx_engine_sleeping {}\n\
         # TYPE ptx_engine_epoch gauge\nptx_engine_epoch {}\n\
         # TYPE ptx_active_requests gauge\nptx_active_requests {}\n\
         # TYPE ptx_completed_requests_total counter\nptx_completed_requests_total {}\n\
         # TYPE ptx_prompt_tokens_total counter\nptx_prompt_tokens_total {}\n\
         # TYPE ptx_completion_tokens_total counter\nptx_completion_tokens_total {}\n",
        u8::from(s.phase == EnginePhase::Ready),
        u8::from(s.phase == EnginePhase::Sleeping),
        s.epoch,
        s.active_requests,
        app.counters.completed.load(Ordering::Relaxed),
        app.counters.prompt_tokens.load(Ordering::Relaxed),
        app.counters.completion_tokens.load(Ordering::Relaxed),
    );
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}
async fn is_sleeping(State(app): State<ControlPlane>) -> Json<Value> {
    Json(json!({"is_sleeping":app.snapshot().phase==EnginePhase::Sleeping}))
}
#[derive(Deserialize)]
struct SleepQuery {
    level: u8,
}
async fn sleep(
    State(app): State<ControlPlane>,
    Query(query): Query<SleepQuery>,
) -> ApiResult<Json<Snapshot>> {
    if query.level != 1 {
        return Err(ApiError::invalid("only sleep level 1 is supported"));
    }
    app.execute(Operation::Sleep).await
}
async fn wake(State(app): State<ControlPlane>) -> ApiResult<Json<Snapshot>> {
    app.execute(Operation::Wake).await
}
async fn load(
    State(app): State<ControlPlane>,
    Json(model): Json<LoadedModelInfo>,
) -> ApiResult<Json<Snapshot>> {
    app.execute(Operation::Load(model)).await
}

async fn state(State(app): State<ControlPlane>) -> Json<Value> {
    let sample = app.telemetry.measure().await;
    let mut value = json!(app.snapshot());
    value["engine_git_revision"] = json!(option_env!("PTX_SERVE_GIT_REVISION"));
    value["process_rss_mib"] = json!(telemetry::process_rss_mib());
    value["vram_mib_per_gpu"] = json!(sample.as_ref().ok().map(|s| s.vram_mib_per_gpu));
    value["ct211_ram_mib"] = json!(sample.as_ref().ok().map(|s| s.ct211_ram_mib));
    value["telemetry_error"] = json!(sample.err());
    Json(value)
}

async fn models(State(app): State<ControlPlane>) -> Json<Value> {
    let snapshot = app.snapshot();
    let data = snapshot
        .loaded_model
        .into_iter()
        .map(|m| {
            json!({
                "id":m.id,"object":"model","created":0,"owned_by":"ptx-serve"
            })
        })
        .collect::<Vec<_>>();
    Json(json!({"object":"list","data":data}))
}
