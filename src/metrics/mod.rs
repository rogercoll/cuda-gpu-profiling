//! The process's exact GPU usage, counted from every CUDA record whether
//! sampling reports it or not, exported as OTLP metrics.

mod otlp;
mod usage;

pub(crate) use otlp::{shutdown, start};
pub(crate) use usage::GpuUsage;
