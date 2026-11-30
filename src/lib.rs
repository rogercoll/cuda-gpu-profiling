mod activity;
mod agent;
mod callback;
mod cupti;
mod error;
// Not fired yet: the probe switches to otel_gpu_v1 in the next change.
#[allow(dead_code)]
mod event;
mod probes;

use agent::Agent;

/// Called by the CUDA driver after it loads this library through
/// `CUDA_INJECTION64_PATH`. The name and signature are fixed by the driver.
/// Returning 1 means success.
#[no_mangle]
#[allow(non_snake_case)]
pub extern "C" fn InitializeInjection() -> i32 {
    // Our own variable: RUST_LOG belongs to the host app if it is Rust
    let _ = env_logger::Builder::from_env(
        env_logger::Env::new().filter_or("CUDAPROFILING_LOG", "warn"),
    )
    .try_init();

    log::info!("agent loaded");
    if let Err(e) = Agent::init().and_then(|agent| agent.start()) {
        log::error!("agent: {e}");
    }
    1
}
