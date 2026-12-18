//! Exports the GPU usage as OTLP metrics with the OpenTelemetry SDK.
//! Endpoint, resource and interval come from the standard OTEL_* variables.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};

use opentelemetry::metrics::{AsyncInstrument, MeterProvider as _};
use opentelemetry::{InstrumentationScope, Key, KeyValue};
use opentelemetry_sdk::metrics::SdkMeterProvider;
use opentelemetry_sdk::Resource;
use opentelemetry_semantic_conventions::attribute::{
    HW_ID, HW_NAME, HW_PARENT, PROCESS_PID, SERVICE_INSTANCE_ID,
};

use super::usage::{Gpu, GpuUsage, DIRECTIONS};
use crate::device::Device;
use crate::error::{Error, Result};

/// Time the GPU spent running the process's kernels.
/// Counter in `s`, by [`HW_ID`] and [`HW_NAME`]
const GPU_KERNEL_TIME: &str = "gpu.kernel.time";
/// Kernels the GPU ran for the process.
/// Counter in `{execution}`, by [`HW_ID`] and [`HW_NAME`]
const GPU_KERNEL_EXECUTIONS: &str = "gpu.kernel.executions";
/// Time the GPU spent copying memory for the process.
/// Counter in `s`, by [`HW_ID`], [`HW_NAME`] and [`CUDA_MEMCPY_KIND`]
const GPU_MEMORY_COPY_TIME: &str = "gpu.memory.copy.time";
/// Memory copies the GPU did for the process.
/// Counter in `{copy}`, by [`HW_ID`], [`HW_NAME`] and [`CUDA_MEMCPY_KIND`]
const GPU_MEMORY_COPIES: &str = "gpu.memory.copies";
/// Bytes the GPU copied for the process.
/// Counter in `By`, by [`HW_ID`], [`HW_NAME`] and [`CUDA_MEMCPY_KIND`]
const GPU_MEMORY_COPY_IO: &str = "gpu.memory.copy.io";
/// Time the GPU spent filling memory for the process (memset).
/// Counter in `s`, by [`HW_ID`] and [`HW_NAME`]
const GPU_MEMORY_FILL_TIME: &str = "gpu.memory.fill.time";
/// Memory fills the GPU did for the process.
/// Counter in `{fill}`, by [`HW_ID`] and [`HW_NAME`]
const GPU_MEMORY_FILLS: &str = "gpu.memory.fills";
/// Bytes the GPU filled for the process.
/// Counter in `By`, by [`HW_ID`] and [`HW_NAME`]
const GPU_MEMORY_FILL_IO: &str = "gpu.memory.fill.io";

/// The direction of a copy: `HtoD`, `DtoH`, `DtoD` or `HtoH`, as OBI names it
const CUDA_MEMCPY_KIND: &str = "cuda.memcpy.kind";
/// The GPU instance a MIG slice is on its GPU ([`HW_PARENT`]), DCGM's `GPU_I_ID`
const NVIDIA_MIG_GPU_INSTANCE_ID: &str = "nvidia.mig.gpu_instance.id";

static PROVIDER: OnceLock<SdkMeterProvider> = OnceLock::new();

// A counter's values on one GPU, with the copy direction of each, if any
type Values = Vec<(u64, Option<&'static str>)>;

/// Exports `usage` until `shutdown`; `device` names the GPU of a CUDA ordinal
pub(crate) fn start(
    usage: &'static GpuUsage,
    device: impl Fn(u32) -> Option<Device> + Send + Sync + 'static,
) -> Result<()> {
    let exporter = opentelemetry_otlp::MetricExporter::builder()
        .with_http()
        .build()
        .map_err(|e| Error::Otlp(e.to_string()))?;
    // The SDK's default resource (service.name, OTEL_RESOURCE_ATTRIBUTES), plus
    // the PID, and one series per process: restarted runs and the workers of
    // one pod must not share counters. The PID goes after a service.instance.id
    // set in OTEL_RESOURCE_ATTRIBUTES (e.g. the pod IP), or after the hostname.
    let pid = std::process::id();
    let instance = match Resource::builder()
        .build()
        .get(&Key::from_static_str(SERVICE_INSTANCE_ID))
    {
        Some(id) => id.to_string(),
        None => {
            let mut name = [0u8; 256];
            if unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len()) } == 0 {
                std::ffi::CStr::from_bytes_until_nul(&name)
                    .map(|h| h.to_string_lossy().into_owned())
                    .unwrap_or_default()
            } else {
                String::new()
            }
        }
    };
    let resource = Resource::builder()
        .with_attributes([
            KeyValue::new(PROCESS_PID, i64::from(pid)),
            KeyValue::new(SERVICE_INSTANCE_ID, format!("{instance}:{pid}")),
        ])
        .build();
    let provider = SdkMeterProvider::builder()
        .with_resource(resource)
        .with_periodic_exporter(exporter)
        .build();
    let meter = provider.meter_with_scope(
        InstrumentationScope::builder("cudaprofiling")
            .with_version(env!("CARGO_PKG_VERSION"))
            .build(),
    );

    let device = Arc::new(device);
    // The values `read` gives for every GPU that did work, with their attributes
    let observations = move |read: fn(&Gpu) -> Values| {
        let device = device.clone();
        move || {
            let mut observations = Vec::new();
            for (ordinal, gpu) in usage.gpus() {
                let gpu_attributes = device(ordinal).map(Device::attributes).unwrap_or_default();
                for (value, direction) in read(gpu) {
                    let mut attributes = gpu_attributes.clone();
                    attributes.extend(direction.map(|d| KeyValue::new(CUDA_MEMCPY_KIND, d)));
                    observations.push((value, attributes));
                }
            }
            observations
        }
    };
    let seconds = |read| {
        let observations = observations(read);
        move |counter: &dyn AsyncInstrument<f64>| {
            for (ns, attributes) in observations() {
                counter.observe(ns as f64 / 1e9, &attributes);
            }
        }
    };
    let count = |read| {
        let observations = observations(read);
        move |counter: &dyn AsyncInstrument<u64>| {
            for (value, attributes) in observations() {
                counter.observe(value, &attributes);
            }
        }
    };

    meter
        .f64_observable_counter(GPU_KERNEL_TIME)
        .with_unit("s")
        .with_description("Time the GPU spent running the process's kernels")
        .with_callback(seconds(|gpu| {
            vec![(gpu.kernels.time_ns.load(Relaxed), None)]
        }))
        .build();
    meter
        .u64_observable_counter(GPU_KERNEL_EXECUTIONS)
        .with_unit("{execution}")
        .with_description("Kernels the GPU ran for the process")
        .with_callback(count(|gpu| {
            vec![(gpu.kernels.executions.load(Relaxed), None)]
        }))
        .build();
    // Copies by direction, leaving out directions never used
    meter
        .f64_observable_counter(GPU_MEMORY_COPY_TIME)
        .with_unit("s")
        .with_description("Time the GPU spent copying memory for the process")
        .with_callback(seconds(|gpu| {
            DIRECTIONS
                .iter()
                .zip(&gpu.copies)
                .filter(|(_, copy)| copy.operations.load(Relaxed) > 0)
                .map(|(&direction, copy)| (copy.time_ns.load(Relaxed), Some(direction)))
                .collect()
        }))
        .build();
    meter
        .u64_observable_counter(GPU_MEMORY_COPIES)
        .with_unit("{copy}")
        .with_description("Memory copies the GPU did for the process")
        .with_callback(count(|gpu| {
            DIRECTIONS
                .iter()
                .zip(&gpu.copies)
                .filter(|(_, copy)| copy.operations.load(Relaxed) > 0)
                .map(|(&direction, copy)| (copy.operations.load(Relaxed), Some(direction)))
                .collect()
        }))
        .build();
    meter
        .u64_observable_counter(GPU_MEMORY_COPY_IO)
        .with_unit("By")
        .with_description("Bytes the GPU copied for the process")
        .with_callback(count(|gpu| {
            DIRECTIONS
                .iter()
                .zip(&gpu.copies)
                .filter(|(_, copy)| copy.operations.load(Relaxed) > 0)
                .map(|(&direction, copy)| (copy.bytes.load(Relaxed), Some(direction)))
                .collect()
        }))
        .build();
    meter
        .f64_observable_counter(GPU_MEMORY_FILL_TIME)
        .with_unit("s")
        .with_description("Time the GPU spent filling memory for the process")
        .with_callback(seconds(|gpu| vec![(gpu.fills.time_ns.load(Relaxed), None)]))
        .build();
    meter
        .u64_observable_counter(GPU_MEMORY_FILLS)
        .with_unit("{fill}")
        .with_description("Memory fills the GPU did for the process")
        .with_callback(count(|gpu| {
            vec![(gpu.fills.operations.load(Relaxed), None)]
        }))
        .build();
    meter
        .u64_observable_counter(GPU_MEMORY_FILL_IO)
        .with_unit("By")
        .with_description("Bytes the GPU filled for the process")
        .with_callback(count(|gpu| vec![(gpu.fills.bytes.load(Relaxed), None)]))
        .build();

    let _ = PROVIDER.set(provider);
    Ok(())
}

impl Device {
    // A MIG slice also says where it is, so its metrics join DCGM's by UUID and GPU_I_ID
    fn attributes(self) -> Vec<KeyValue> {
        let mut attributes = vec![
            KeyValue::new(HW_ID, self.uuid),
            KeyValue::new(HW_NAME, self.name),
        ];
        attributes.extend(self.mig.into_iter().flat_map(|mig| {
            [
                KeyValue::new(HW_PARENT, mig.parent),
                KeyValue::new(NVIDIA_MIG_GPU_INSTANCE_ID, i64::from(mig.gpu_instance)),
            ]
        }));
        attributes
    }
}

/// Exports one last time and stops, at exit
pub(crate) fn shutdown() {
    if let Some(Err(e)) = PROVIDER.get().map(SdkMeterProvider::shutdown) {
        log::warn!("otlp: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Mig;

    // The first half of a GPU split in two, as DCGM labels it:
    // UUID="GPU-5a0c4e7b-93d2-4f6a-8b1e-2c7d9f3a6e10", GPU_I_ID="1"
    #[test]
    fn mig_slice_joins_dcgm() {
        let device = Device {
            uuid: "MIG-ef7d1b2a-0a4b-1122-3344-556677889900".into(),
            name: "NVIDIA A100-SXM4-80GB".into(),
            mig: Some(Mig {
                parent: "GPU-5a0c4e7b-93d2-4f6a-8b1e-2c7d9f3a6e10".into(),
                gpu_instance: 1,
            }),
        };
        assert_eq!(
            device.attributes(),
            vec![
                KeyValue::new(HW_ID, "MIG-ef7d1b2a-0a4b-1122-3344-556677889900"),
                KeyValue::new(HW_NAME, "NVIDIA A100-SXM4-80GB"),
                KeyValue::new(HW_PARENT, "GPU-5a0c4e7b-93d2-4f6a-8b1e-2c7d9f3a6e10"),
                KeyValue::new(NVIDIA_MIG_GPU_INSTANCE_ID, 1),
            ]
        );
    }

    #[test]
    fn gpu_has_no_parent() {
        let device = Device {
            uuid: "GPU-ef7d1b2a-0a4b-1122-3344-556677889900".into(),
            name: "NVIDIA L4".into(),
            mig: None,
        };
        assert_eq!(
            device.attributes(),
            vec![
                KeyValue::new(HW_ID, "GPU-ef7d1b2a-0a4b-1122-3344-556677889900"),
                KeyValue::new(HW_NAME, "NVIDIA L4"),
            ]
        );
    }
}
