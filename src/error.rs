use crate::cupti::sys;

/// Every way the agent can fail
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// libcupti couldn't be loaded (dlerror message)
    #[error("dlopen: {0}")]
    Load(String),

    /// A CUPTI function is missing, e.g. an older libcupti
    #[error("dlsym {name}: {reason}")]
    Symbol { name: String, reason: String },

    /// The thread following the profiler could not start
    #[error("spawn: {0}")]
    Thread(std::io::Error),

    /// The OTLP metrics exporter could not be built
    #[cfg(feature = "otlp")]
    #[error("otlp: {0}")]
    Otlp(String),

    /// An NVML call returned something other than NVML_SUCCESS
    #[error("{function} failed with NVML error {code}")]
    Nvml { function: &'static str, code: i32 },

    /// A CUPTI call returned something other than CUPTI_SUCCESS
    #[error("{function} failed with CUPTI error {code}")]
    Cupti {
        function: &'static str,
        code: sys::CUptiResult,
    },
}

pub type Result<T> = std::result::Result<T, Error>;
