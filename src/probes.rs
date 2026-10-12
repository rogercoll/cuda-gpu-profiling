//! USDT probes the profiler attaches to.

// Fired on the app thread at each kernel launch: eBPF captures the correlation_id
pub fn launch(correlation_id: u32) {
    probe::probe!(gpuprofiling, launch, correlation_id);
}
