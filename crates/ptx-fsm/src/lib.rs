//! Admission and phase changes share a mutex. No lock spans an await or backend call.
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::Notify;

pub const VRAM_LIMIT_MIB_PER_GPU: u64 = 16_311;
pub const SLEEP_VRAM_MAX_MIB_PER_GPU: u64 = 1_024;
pub const CT211_RAM_LIMIT_MIB: u64 = 32_768;
pub const SLEEP_RAM_MAX_MIB: u64 = 28_672;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct MemoryUsage {
    pub vram_mib_per_gpu: [u64; 2],
    pub ct211_ram_mib: u64,
}

pub struct MemoryBudgetGuard;

impl MemoryBudgetGuard {
    pub fn check(usage: MemoryUsage) -> Result<(), EngineError> {
        let vram = usage.vram_mib_per_gpu;
        if vram.iter().any(|&n| n > VRAM_LIMIT_MIB_PER_GPU)
            || usage.ct211_ram_mib > CT211_RAM_LIMIT_MIB
        {
            return Err(EngineError::HardwareLimit(usage));
        }
        if vram.iter().any(|&n| n > SLEEP_VRAM_MAX_MIB_PER_GPU)
            || usage.ct211_ram_mib > SLEEP_RAM_MAX_MIB
        {
            return Err(EngineError::SleepBudget(usage));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum EnginePhase {
    Idle,
    Loading,
    Ready,
    Draining,
    Sleeping,
    Waking,
    Faulted,
}

impl EnginePhase {
    pub fn allows(self, next: Self) -> bool {
        use EnginePhase::*;
        matches!(
            (self, next),
            (Idle | Faulted | Draining, Loading)
                | (Loading | Waking, Ready)
                | (Ready, Draining)
                | (Draining, Sleeping)
                | (Sleeping, Waking)
                | (
                    Idle | Loading | Ready | Draining | Sleeping | Waking,
                    Faulted
                )
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFamily {
    Inkling2,
    Qwen4,
    NemoChonk,
    MuseGlimmer,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedModelInfo {
    pub id: String,
    pub family: ModelFamily,
    pub path: PathBuf,
    pub quant: String,
    pub revision_sha256: String,
}

/// Original draft API.
pub type LoadedModel = LoadedModelInfo;

impl LoadedModelInfo {
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.id.trim().is_empty()
            || self.path.as_os_str().is_empty()
            || self.quant.trim().is_empty()
            || self.revision_sha256.len() != 64
            || !self.revision_sha256.bytes().all(|c| c.is_ascii_hexdigit())
        {
            return Err(EngineError::InvalidModel);
        }
        Ok(())
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EngineError {
    #[error("cannot transition from {0:?} to {1:?}")]
    InvalidTransition(EnginePhase, EnginePhase),
    #[error("engine is {0:?}")]
    Unavailable(EnginePhase),
    #[error("{0} requests still running")]
    Busy(usize),
    #[error("epoch exhausted")]
    EpochExhausted,
    #[error("model id, path, quant and 64-digit hex revision_sha256 are required")]
    InvalidModel,
    #[error("missing memory measurements")]
    MissingMeasurement,
    #[error("memory measurements exceed CT211 hardware limits: {0:?}")]
    HardwareLimit(MemoryUsage),
    #[error("sleep memory budget exceeded: {0:?}")]
    SleepBudget(MemoryUsage),
}

#[derive(Debug, Clone, Serialize)]
pub struct Snapshot {
    pub phase: EnginePhase,
    pub epoch: u64,
    pub transition_reason: String,
    pub last_error: Option<String>,
    pub loaded_model: Option<LoadedModelInfo>,
    pub active_requests: usize,
}

struct Inner {
    state: Mutex<Snapshot>,
    drained: Notify,
}

#[derive(Clone)]
pub struct Engine(Arc<Inner>);

impl Default for Engine {
    fn default() -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(Snapshot {
                phase: EnginePhase::Idle,
                epoch: 0,
                transition_reason: "startup".into(),
                last_error: None,
                loaded_model: None,
                active_requests: 0,
            }),
            drained: Notify::new(),
        }))
    }
}

impl Engine {
    pub fn snapshot(&self) -> Snapshot {
        self.0.state.lock().unwrap().clone()
    }

    pub fn admit(&self) -> Result<RequestGuard, EngineError> {
        let mut state = self.0.state.lock().unwrap();
        if state.phase != EnginePhase::Ready {
            return Err(EngineError::Unavailable(state.phase));
        }
        let model_id = state
            .loaded_model
            .as_ref()
            .expect("Ready requires a model")
            .id
            .clone();
        state.active_requests += 1;
        Ok(RequestGuard {
            inner: self.0.clone(),
            model_id,
        })
    }

    /// Call after begin_drain. No further admissions are possible while draining.
    pub async fn wait_drained(&self) {
        loop {
            // Register before checking the count so the final Drop cannot be missed.
            let notified = self.0.drained.notified();
            if self.0.state.lock().unwrap().active_requests == 0 {
                return;
            }
            notified.await;
        }
    }

    fn transition(
        &self,
        target: EnginePhase,
        reason: &str,
        model: Option<LoadedModelInfo>,
        usage: Option<MemoryUsage>,
    ) -> Result<(), EngineError> {
        use EnginePhase::*;
        let mut state = self.0.state.lock().unwrap();
        let from = state.phase;
        if !from.allows(target) || (target == Ready && (from == Loading) != model.is_some()) {
            return Err(EngineError::InvalidTransition(from, target));
        }
        let active = state.active_requests;
        if matches!(target, Loading | Sleeping) && active != 0 {
            return Err(EngineError::Busy(active));
        }
        if let Some(model) = &model {
            model.validate()?;
        }
        let epoch = state
            .epoch
            .checked_add(1)
            .ok_or(EngineError::EpochExhausted)?;
        let mut failure = None;
        if target == Sleeping {
            failure = usage
                .ok_or(EngineError::MissingMeasurement)
                .and_then(MemoryBudgetGuard::check)
                .err();
        }
        state.epoch = epoch;
        state.phase = if failure.is_some() { Faulted } else { target };
        state.transition_reason = if failure.is_some() {
            "level 1 memory check failed".into()
        } else {
            reason.into()
        };
        match state.phase {
            Loading => state.loaded_model = None,
            Ready => {
                if let Some(model) = model {
                    state.loaded_model = Some(model);
                }
                state.last_error = None;
            }
            Faulted => {
                state.last_error = Some(
                    failure
                        .as_ref()
                        .map_or_else(|| reason.into(), ToString::to_string),
                )
            }
            _ => {}
        }
        failure.map_or(Ok(()), Err)
    }

    pub fn begin_load(&self, reason: &str) -> Result<(), EngineError> {
        self.transition(EnginePhase::Loading, reason, None, None)
    }
    pub fn finish_load(&self, model: LoadedModelInfo) -> Result<(), EngineError> {
        self.transition(EnginePhase::Ready, "model loaded", Some(model), None)
    }
    pub fn begin_drain(&self, reason: &str) -> Result<(), EngineError> {
        self.transition(EnginePhase::Draining, reason, None, None)
    }
    pub fn finish_sleep(&self, usage: Option<MemoryUsage>) -> Result<(), EngineError> {
        self.transition(EnginePhase::Sleeping, "level 1 memory check", None, usage)
    }
    pub fn begin_wake(&self) -> Result<(), EngineError> {
        self.transition(EnginePhase::Waking, "wake requested", None, None)
    }
    pub fn finish_wake(&self) -> Result<(), EngineError> {
        self.transition(EnginePhase::Ready, "model restored", None, None)
    }
    pub fn fault(&self, error: &str) -> Result<(), EngineError> {
        self.transition(EnginePhase::Faulted, error, None, None)
    }
}

#[must_use = "keep the guard until the last response token or cancellation"]
pub struct RequestGuard {
    inner: Arc<Inner>,
    pub model_id: String,
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        let mut state = self.inner.state.lock().unwrap();
        state.active_requests -= 1;
        if state.active_requests == 0 {
            drop(state);
            self.inner.drained.notify_waiters();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use EnginePhase::*;
    const LIMIT: MemoryUsage = MemoryUsage {
        vram_mib_per_gpu: [1024, 1024],
        ct211_ram_mib: 28672,
    };

    fn model() -> LoadedModelInfo {
        LoadedModelInfo {
            id: "test".into(),
            family: ModelFamily::Inkling2,
            path: "/model".into(),
            quant: "NVFP4".into(),
            revision_sha256: "a".repeat(64),
        }
    }

    fn at(phase: EnginePhase) -> Engine {
        let e = Engine::default();
        if phase == Idle {
            return e;
        }
        if phase == Faulted {
            e.fault("test").unwrap();
            return e;
        }
        e.begin_load("test").unwrap();
        if phase == Loading {
            return e;
        }
        e.finish_load(model()).unwrap();
        if phase == Ready {
            return e;
        }
        e.begin_drain("test").unwrap();
        if phase == Draining {
            return e;
        }
        e.finish_sleep(Some(LIMIT)).unwrap();
        if phase == Waking {
            e.begin_wake().unwrap();
        }
        e
    }

    #[test]
    fn all_49_phase_pairs() {
        let phases = [Idle, Loading, Ready, Draining, Sleeping, Waking, Faulted];
        let allowed: [&[EnginePhase]; 7] = [
            &[Loading, Faulted],
            &[Ready, Faulted],
            &[Draining, Faulted],
            &[Loading, Sleeping, Faulted],
            &[Waking, Faulted],
            &[Ready, Faulted],
            &[Loading],
        ];
        for (from, row) in phases.into_iter().zip(allowed) {
            for to in phases {
                let e = at(from);
                let before = e.snapshot();
                let result = match to {
                    Idle => e.transition(Idle, "forbidden", None, None),
                    Loading => e.begin_load("load"),
                    Ready if from == Waking => e.finish_wake(),
                    Ready => e.finish_load(model()),
                    Draining => e.begin_drain("drain"),
                    Sleeping => e.finish_sleep(Some(LIMIT)),
                    Waking => e.begin_wake(),
                    Faulted => e.fault("error"),
                };
                let ok = row.contains(&to);
                assert_eq!(result.is_ok(), ok, "{from:?} -> {to:?}");
                let after = e.snapshot();
                assert_eq!(after.epoch, before.epoch + u64::from(ok));
                assert_eq!(after.phase, if ok { to } else { from });
                assert_eq!(e.admit().is_ok(), after.phase == Ready);
                if after.phase == Ready {
                    assert_eq!(after.loaded_model, Some(model()));
                }
            }
        }
    }

    #[test]
    fn ready_requires_correct_completion_and_no_epoch_wrap() {
        let e = at(Loading);
        assert!(e.finish_wake().is_err());
        let mut invalid = model();
        invalid.revision_sha256.clear();
        assert_eq!(e.finish_load(invalid), Err(EngineError::InvalidModel));
        assert!(at(Waking).finish_load(model()).is_err());
        e.0.state.lock().unwrap().epoch = u64::MAX;
        assert_eq!(e.finish_load(model()), Err(EngineError::EpochExhausted));
        assert_eq!(e.snapshot().phase, Loading);
    }

    #[tokio::test]
    async fn drain_waits_for_last_drop_and_blocks_new_work() {
        let e = at(Ready);
        let (a, b) = (e.admit().unwrap(), e.admit().unwrap());
        e.begin_drain("sleep").unwrap();
        assert!(e.admit().is_err());
        assert_eq!(e.begin_load("reload"), Err(EngineError::Busy(2)));
        drop(a);
        assert_eq!(e.finish_sleep(Some(LIMIT)), Err(EngineError::Busy(1)));
        let waiter = tokio::spawn({
            let e = e.clone();
            async move { e.wait_drained().await }
        });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());
        drop(b);
        tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
            .await
            .unwrap()
            .unwrap();
        e.finish_sleep(Some(LIMIT)).unwrap();
        assert_eq!(e.snapshot().active_requests, 0);
    }

    #[tokio::test]
    async fn cancellation_releases_a_guard_and_wakes_all_waiters() {
        let engine = at(Ready);
        let guard = engine.admit().unwrap();
        let task = tokio::spawn(async move {
            let _guard = guard;
            std::future::pending::<()>().await
        });
        engine.begin_drain("cancel").unwrap();
        let waiters = [0, 1].map(|_| {
            let e = engine.clone();
            tokio::spawn(async move { e.wait_drained().await })
        });
        tokio::task::yield_now().await;
        task.abort();
        for waiter in waiters {
            tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
                .await
                .unwrap()
                .unwrap();
        }
        assert_eq!(engine.snapshot().active_requests, 0);
        engine.finish_sleep(Some(LIMIT)).unwrap();
        engine.begin_wake().unwrap();
        engine.finish_wake().unwrap();
        assert_eq!(engine.snapshot().loaded_model, Some(model()));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn panic_unwinds_guard_and_wakes_drain_without_poisoning() {
        let engine = at(Ready);
        let guard = engine.admit().unwrap();
        engine.begin_drain("request panic").unwrap();

        let (started, waiting) = tokio::sync::oneshot::channel();
        let waiter = tokio::spawn({
            let engine = engine.clone();
            async move {
                // On this single-thread runtime send does not yield. The waiter
                // reaches the pending Notify before the test can spawn the panic.
                started.send(()).unwrap();
                engine.wait_drained().await;
            }
        });
        waiting.await.unwrap();
        assert!(!waiter.is_finished());
        assert_eq!(engine.snapshot().active_requests, 1);

        let worker = tokio::spawn(async move {
            let _guard = guard;
            panic!("intentional request panic");
        });
        assert!(worker.await.unwrap_err().is_panic());
        tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
            .await
            .expect("last guard did not notify the drain waiter")
            .unwrap();
        assert!(!engine.0.state.is_poisoned());
        let drained = engine.snapshot();
        assert_eq!(
            (drained.phase, drained.epoch, drained.active_requests),
            (Draining, 3, 0)
        );
        engine.finish_sleep(Some(LIMIT)).unwrap();
        assert_eq!(engine.snapshot().phase, Sleeping);
    }

    #[test]
    fn fails_closed_on_missing_or_excessive_memory() {
        for usage in [
            None,
            Some(MemoryUsage {
                vram_mib_per_gpu: [1025, 0],
                ..LIMIT
            }),
            Some(MemoryUsage {
                vram_mib_per_gpu: [0, 1025],
                ..LIMIT
            }),
            Some(MemoryUsage {
                ct211_ram_mib: 28673,
                ..LIMIT
            }),
            Some(MemoryUsage {
                vram_mib_per_gpu: [16312, 0],
                ..LIMIT
            }),
            Some(MemoryUsage {
                ct211_ram_mib: 32769,
                ..LIMIT
            }),
        ] {
            let e = at(Draining);
            assert!(e.finish_sleep(usage).is_err());
            let s = e.snapshot();
            assert_eq!(s.phase, Faulted);
            assert!(s.last_error.is_some());
            e.begin_load("recover").unwrap();
            e.finish_load(model()).unwrap();
            assert!(e.snapshot().last_error.is_none());
        }
    }
}
