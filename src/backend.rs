//! CPU-first automatic ONNX provider selection with measured GPU opt-in.
use anyhow::{Context, Result};
use ort::{
    environment::Environment,
    ep::{self, ExecutionProvider},
    session::Session,
};
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};

static RUNTIME_ENVIRONMENT: Mutex<Option<(Option<PathBuf>, Environment)>> = Mutex::new(None);
pub(crate) fn shared_environment(runtime: Option<&Path>, threads: usize) -> Result<Environment> {
    let requested = runtime.map(Path::canonicalize).transpose()?;
    let mut slot = RUNTIME_ENVIRONMENT
        .lock()
        .map_err(|_| anyhow::anyhow!("ONNX environment lock poisoned"))?;
    if let Some((path, environment)) = slot.as_ref() {
        anyhow::ensure!(
            requested.is_none() || *path == requested,
            "Only one ONNX Runtime library can be used per process"
        );
        return Ok(environment.clone());
    }
    let builder = match &requested {
        Some(path) => ort::init_from(path).context("Load installed ONNX Runtime")?,
        None => ort::init(),
    };
    let pool = ort::environment::GlobalThreadPoolOptions::default()
        .with_intra_threads(threads)?
        .with_spin_control(false)?;
    let environment = builder
        .with_name("iron-processor")
        .with_telemetry(false)
        .with_global_thread_pool(pool)
        .build()?;
    *slot = Some((requested, environment.clone()));
    Ok(environment)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DevicePreference {
    #[default]
    Auto,
    Cpu,
}

pub struct AdaptiveSession {
    cpu: Session,
    gpu: Option<Session>,
    gpu_name: &'static str,
    selected_gpu: bool,
    pending: bool,
    reason: String,
}

impl AdaptiveSession {
    pub fn new(
        runtime: &Path,
        model: &Path,
        threads: usize,
        preference: DevicePreference,
    ) -> Result<Self> {
        let environment = shared_environment(Some(runtime), threads)?;
        let cpu = Self::builder(&environment, threads)?.commit_from_file(model)?;
        let mut gpu = None;
        let mut gpu_name = "";
        let mut reason = "CPU requested".to_string();
        if preference == DevicePreference::Auto {
            reason = "No compatible GPU execution provider exposed by ONNX Runtime".to_string();
            for (available, name, provider) in [
                (
                    ep::OpenVINO::is_available().unwrap_or(false),
                    "OpenVINO GPU",
                    ep::OpenVINO::default()
                        .with_device_type("GPU")
                        .with_precision("FP32")
                        .build(),
                ),
                (
                    ep::CUDA::is_available().unwrap_or(false),
                    "CUDA GPU",
                    ep::CUDA::default().build(),
                ),
            ] {
                if !available {
                    continue;
                }
                let candidate = Self::builder(&environment, threads)?
                    .with_execution_providers([provider.error_on_failure()])
                    .map_err(|e| anyhow::anyhow!("{e}"))
                    .and_then(|mut b| b.commit_from_file(model).map_err(Into::into));
                match candidate {
                    Ok(session) => {
                        gpu = Some(session);
                        gpu_name = name;
                        reason = "GPU available; awaiting benchmark".into();
                        break;
                    }
                    Err(error) => {
                        reason = format!("{name} unavailable for model: {error}");
                    }
                }
            }
        }
        let pending = gpu.is_some();
        Ok(Self {
            cpu,
            gpu,
            gpu_name,
            selected_gpu: false,
            pending,
            reason,
        })
    }

    fn builder(
        environment: &Environment,
        threads: usize,
    ) -> Result<ort::session::builder::SessionBuilder> {
        Ok(Session::builder(environment)?
            .with_independent_thread_pool()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_log_level(ort::logging::LogLevel::Error)
            .map_err(|e| anyhow::anyhow!("{e}"))?)
    }

    pub fn backend(&self) -> &str {
        if self.selected_gpu {
            self.gpu_name
        } else {
            "CPU (ONNX Runtime)"
        }
    }
    pub fn reason(&self) -> &str {
        &self.reason
    }

    /// Benchmark representative inputs only when a GPU session is usable.
    /// Retain the CPU session for immediate fallback on execution failure.
    pub fn run<T>(&mut self, mut inference: impl FnMut(&mut Session) -> Result<T>) -> Result<T> {
        if self.pending {
            self.pending = false;
            let _ = inference(&mut self.cpu)?;
            let start = Instant::now();
            let cpu_result = inference(&mut self.cpu)?;
            let cpu_time = start.elapsed();
            if let Some(gpu) = self.gpu.as_mut() {
                let candidate = (|| -> Result<(T, std::time::Duration)> {
                    let _ = inference(gpu)?;
                    let start = Instant::now();
                    let result = inference(gpu)?;
                    Ok((result, start.elapsed()))
                })();
                match candidate {
                    Ok((value, timing)) if timing.as_secs_f64() < cpu_time.as_secs_f64() * 0.90 => {
                        self.selected_gpu = true;
                        self.reason = format!(
                            "GPU faster in warm benchmark ({:.1} vs {:.1} ms)",
                            timing.as_secs_f64() * 1000.,
                            cpu_time.as_secs_f64() * 1000.
                        );
                        return Ok(value);
                    }
                    Ok((_, timing)) => {
                        self.reason = format!(
                            "CPU retained: {:.1} vs {:.1} ms GPU",
                            cpu_time.as_secs_f64() * 1000.,
                            timing.as_secs_f64() * 1000.
                        )
                    }
                    Err(err) => self.reason = format!("GPU inference failed: {err}"),
                }
            }
            self.gpu = None;
            return Ok(cpu_result);
        }
        if self.selected_gpu {
            if let Some(gpu) = self.gpu.as_mut() {
                match inference(gpu) {
                    Ok(result) => return Ok(result),
                    Err(err) => {
                        self.reason = format!("GPU execution failed; CPU fallback: {err}");
                    }
                }
            }
            self.selected_gpu = false;
            self.gpu = None;
        }
        inference(&mut self.cpu)
    }
}
