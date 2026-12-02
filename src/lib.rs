mod activity;
mod agent;
mod callback;
mod cupti;
mod device;
mod dl;
mod error;
mod event;
#[cfg(feature = "otlp")]
mod metrics;
mod probes;
mod sampling;

use agent::Agent;
use sampling::Sampling;

// Kept calls per second by default: per kernel, and of memory calls
const SAMPLE_RATE: u64 = 20;
const GRAPH_SAMPLE_RATE: u64 = 20;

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

    let rate = |name: &str, default: u64| match std::env::var(name) {
        Err(_) => default,
        Ok(value) => value.trim().parse().unwrap_or_else(|_| {
            log::warn!("{name}={value:?} is not a number of calls per second, using {default}");
            default
        }),
    };
    let sample_rate = rate("CUDAPROFILING_SAMPLE_RATE", SAMPLE_RATE);
    // Sampling off also turns it off for graphs, unless their rate is set
    let graph_default = if sample_rate == 0 {
        0
    } else {
        GRAPH_SAMPLE_RATE
    };
    let sampling = Sampling::new(
        sample_rate,
        rate("CUDAPROFILING_GRAPH_SAMPLE_RATE", graph_default),
    );

    // Exact GPU usage as OTLP metrics, to the endpoint of the standard
    // OTEL_EXPORTER_OTLP_* variables
    let metrics = std::env::var("CUDAPROFILING_METRICS").is_ok_and(|v| v == "otlp");

    log::info!("agent loaded");
    let started = Agent::init(sampling).and_then(|agent| {
        agent.start()?;
        #[cfg(feature = "otlp")]
        if metrics {
            metrics::start(agent.usage(), move |gpu| agent.device(gpu))?;
        }
        #[cfg(not(feature = "otlp"))]
        if metrics {
            log::warn!("CUDAPROFILING_METRICS=otlp: built without the otlp feature");
        }
        Ok(())
    });
    if let Err(e) = started {
        log::error!("agent: {e}");
    }
    1
}
