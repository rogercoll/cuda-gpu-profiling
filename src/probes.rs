//! USDT probes the profiler attaches to.

use std::ffi::c_char;

// Fired on the app thread at each kernel launch: eBPF captures the CPU
// stack here and keys it by correlation_id
pub fn launch(correlation_id: u32) {
    probe::probe!(gpuprofiling, launch, correlation_id);
}

// Fired once per kernel record CUPTI delivers. Joins its launch through
// correlation_id; times are CLOCK_MONOTONIC ns
pub fn kernel(
    correlation_id: u32,
    start: u64,
    end: u64,
    device_id: u32,
    stream_id: u32,
    name: *const c_char,
) {
    probe::probe!(
        gpuprofiling,
        kernel,
        correlation_id,
        start,
        end,
        device_id,
        stream_id,
        name
    );
}
