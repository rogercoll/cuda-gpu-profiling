//! What each GPU did for the process, in lock-free counters.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::event::Kind;

// CUDA ordinals counted; work of other GPUs is not
const MAX_GPUS: usize = 16;

/// The copy directions, in the order of `Gpu::copies`
pub(super) const DIRECTIONS: [&str; 4] = ["HtoD", "DtoH", "DtoD", "HtoH"];

#[derive(Default)]
pub(super) struct Kernels {
    pub(super) executions: AtomicU64,
    pub(super) time_ns: AtomicU64,
}

/// Copies or fills
#[derive(Default)]
pub(super) struct Memory {
    pub(super) operations: AtomicU64,
    pub(super) time_ns: AtomicU64,
    pub(super) bytes: AtomicU64,
}

/// What one GPU did for the process
#[derive(Default)]
pub(super) struct Gpu {
    pub(super) kernels: Kernels,
    /// By direction, as in `DIRECTIONS`
    pub(super) copies: [Memory; 4],
    pub(super) fills: Memory,
}

/// The process's exact GPU usage, per CUDA ordinal
#[derive(Default)]
pub(crate) struct GpuUsage {
    gpus: [Gpu; MAX_GPUS],
}

impl GpuUsage {
    /// Counts one record of work
    pub(crate) fn add(&self, gpu: u32, kind: Kind, duration_ns: u64, bytes: u64) {
        let Some(gpu) = self.gpus.get(gpu as usize) else {
            return;
        };
        let memory = match kind {
            Kind::Kernel => {
                gpu.kernels.executions.fetch_add(1, Ordering::Relaxed);
                gpu.kernels
                    .time_ns
                    .fetch_add(duration_ns, Ordering::Relaxed);
                return;
            }
            Kind::Fill => &gpu.fills,
            Kind::CopyHtoD => &gpu.copies[0],
            Kind::CopyDtoH => &gpu.copies[1],
            Kind::CopyDtoD => &gpu.copies[2],
            Kind::CopyHtoH => &gpu.copies[3],
            Kind::Launch => return,
        };
        memory.operations.fetch_add(1, Ordering::Relaxed);
        memory.time_ns.fetch_add(duration_ns, Ordering::Relaxed);
        memory.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// The GPUs that did work, by ordinal
    pub(super) fn gpus(&self) -> impl Iterator<Item = (u32, &Gpu)> {
        let used = |gpu: &Gpu| {
            gpu.kernels.executions.load(Ordering::Relaxed) > 0
                || gpu
                    .copies
                    .iter()
                    .chain([&gpu.fills])
                    .any(|m| m.operations.load(Ordering::Relaxed) > 0)
        };
        (0..).zip(&self.gpus).filter(move |(_, gpu)| used(gpu))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_work_per_gpu_and_kind() {
        let usage = GpuUsage::default();
        usage.add(0, Kind::Kernel, 10, 0);
        usage.add(0, Kind::Kernel, 20, 0);
        usage.add(1, Kind::CopyDtoH, 5, 64);
        // Beyond MAX_GPUS, and not work: ignored
        usage.add(99, Kind::Kernel, 1, 0);
        usage.add(0, Kind::Launch, 1, 0);

        let gpus: Vec<_> = usage.gpus().collect();
        assert_eq!(gpus.iter().map(|(n, _)| *n).collect::<Vec<_>>(), [0, 1]);
        let (kernels, copy) = (&gpus[0].1.kernels, &gpus[1].1.copies[1]);
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        assert_eq!((load(&kernels.executions), load(&kernels.time_ns)), (2, 30));
        assert_eq!(
            (
                load(&copy.operations),
                load(&copy.time_ns),
                load(&copy.bytes)
            ),
            (1, 5, 64)
        );
        assert_eq!(DIRECTIONS[1], "DtoH");
    }
}
