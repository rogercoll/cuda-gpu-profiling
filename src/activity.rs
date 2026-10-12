use std::ffi::{c_void, CStr};
use std::io::Write;

use crate::agent::Agent;
use crate::cupti::{sys, CuptiApi};
use crate::error::Result;
use crate::probes;

// Small on purpose: ~500 kernel records each, so buffers fill and
// come back sooner
const BUFFER_SIZE: usize = 128 * 1024;

/// Records every kernel execution and prints it when CUPTI hands it back
pub fn start(cupti: &CuptiApi) -> Result<()> {
    // Same clock as eBPF's bpf_ktime_get_ns(); must come before activity_enable
    cupti.activity_register_timestamp_callback(monotonic_ns)?;
    // Callbacks must be registered before enabling a kind
    cupti.activity_register_callbacks(on_buffer_request, on_buffer_complete)?;
    cupti.activity_enable(sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)?;
    unsafe { libc::atexit(flush_at_exit) };
    Ok(())
}

// CLOCK_MONOTONIC in ns (CUPTI's default is CLOCK_REALTIME)
pub extern "C" fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

// CUPTI asks for an empty buffer
unsafe extern "C" fn on_buffer_request(
    buffer: *mut *mut u8,
    size: *mut usize,
    max_records: *mut usize,
) {
    // malloc is 16-byte aligned; CUPTI needs 8
    *buffer = libc::malloc(BUFFER_SIZE) as *mut u8;
    *size = if (*buffer).is_null() { 0 } else { BUFFER_SIZE };
    *max_records = 0; // as many as fit
}

// CUPTI returns a buffer with valid_size bytes of records
unsafe extern "C" fn on_buffer_complete(
    _context: sys::CUcontext,
    _stream_id: u32,
    buffer: *mut u8,
    _size: usize,
    valid_size: usize,
) {
    if let Some(agent) = Agent::get() {
        let mut record = std::ptr::null_mut();
        let mut kernels = 0;
        while agent
            .cupti()
            .activity_next_record(buffer, valid_size, &mut record)
        {
            if (*record).kind == sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL {
                let k = &*(record as *const sys::CUpti_ActivityKernel13);
                print_kernel(k);
                probes::kernel(
                    k.correlationId,
                    k.start,
                    k.end,
                    k.deviceId,
                    k.streamId,
                    k.name,
                );
                kernels += 1;
            }
        }
        agent.on_kernels_delivered(kernels);
    }
    libc::free(buffer as *mut c_void);
}

unsafe fn print_kernel(k: &sys::CUpti_ActivityKernel13) {
    let name = if k.name.is_null() {
        "?".into()
    } else {
        CStr::from_ptr(k.name).to_string_lossy()
    };
    let _ = writeln!(
        std::io::stderr(),
        "kernel: {name} (correlation {}) start {}, {} ns, device {} stream {}",
        k.correlationId,
        k.start,
        k.end.saturating_sub(k.start),
        k.deviceId,
        k.streamId
    );
}

// Deliver records still sitting in CUPTI's buffers
extern "C" fn flush_at_exit() {
    if let Some(agent) = Agent::get() {
        let _ = agent
            .cupti()
            .activity_flush_all(sys::CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    }
}
