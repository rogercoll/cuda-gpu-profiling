use std::ffi::{c_void, CStr};

use crate::agent::Agent;
use crate::cupti::{sys, CuptiApi};
use crate::error::Result;
use crate::event::{Event, Kind, Payload};
use crate::probes;

// Small on purpose: ~500 kernel records each, so buffers fill and
// come back sooner
const BUFFER_SIZE: usize = 128 * 1024;

// What CUPTI records while a profiler is attached
const KINDS: [sys::CUpti_ActivityKind; 3] = [
    sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
    sys::CUPTI_ACTIVITY_KIND_MEMCPY,
    sys::CUPTI_ACTIVITY_KIND_MEMSET,
];

/// Prepares recording every kernel, memory copy and fill, reported when
/// CUPTI hands them back. Nothing is recorded until `enable`.
pub fn start(cupti: &CuptiApi) -> Result<()> {
    // Callbacks must be registered before enabling a kind
    cupti.activity_register_callbacks(on_buffer_request, on_buffer_complete)?;
    unsafe { libc::atexit(flush_at_exit) };
    Ok(())
}

pub fn enable(cupti: &CuptiApi) -> Result<()> {
    KINDS
        .iter()
        .try_for_each(|&kind| cupti.activity_enable(kind))
}

pub fn disable(cupti: &CuptiApi) -> Result<()> {
    KINDS
        .iter()
        .try_for_each(|&kind| cupti.activity_disable(kind))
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
        let mut delivered = 0;
        while agent
            .cupti()
            .activity_next_record(buffer, valid_size, &mut record)
        {
            let (kind, correlation_id, device_id, payload) = match (*record).kind {
                sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL => {
                    let k = &*(record as *const sys::CUpti_ActivityKernel13);
                    let name = if k.name.is_null() {
                        &[][..]
                    } else {
                        CStr::from_ptr(k.name).to_bytes()
                    };
                    let payload = Payload {
                        name: name.to_vec(),
                        duration_ns: k.end.saturating_sub(k.start),
                        ..Default::default()
                    };
                    (Kind::Kernel, k.correlationId, k.deviceId, payload)
                }
                sys::CUPTI_ACTIVITY_KIND_MEMCPY => {
                    let m = &*(record as *const sys::CUpti_ActivityMemcpy7);
                    // Copies from or to CUDA arrays, and between GPUs, count
                    // as the GPU's memory
                    let kind = match m.copyKind {
                        sys::CUPTI_ACTIVITY_MEMCPY_KIND_HTOD
                        | sys::CUPTI_ACTIVITY_MEMCPY_KIND_HTOA => Kind::CopyHtoD,
                        sys::CUPTI_ACTIVITY_MEMCPY_KIND_DTOH
                        | sys::CUPTI_ACTIVITY_MEMCPY_KIND_ATOH => Kind::CopyDtoH,
                        sys::CUPTI_ACTIVITY_MEMCPY_KIND_DTOD
                        | sys::CUPTI_ACTIVITY_MEMCPY_KIND_DTOA
                        | sys::CUPTI_ACTIVITY_MEMCPY_KIND_ATOD
                        | sys::CUPTI_ACTIVITY_MEMCPY_KIND_ATOA
                        | sys::CUPTI_ACTIVITY_MEMCPY_KIND_PTOP => Kind::CopyDtoD,
                        sys::CUPTI_ACTIVITY_MEMCPY_KIND_HTOH => Kind::CopyHtoH,
                        _ => continue,
                    };
                    let payload = Payload {
                        duration_ns: m.end.saturating_sub(m.start),
                        bytes: m.bytes,
                        ..Default::default()
                    };
                    (kind, m.correlationId, m.deviceId, payload)
                }
                sys::CUPTI_ACTIVITY_KIND_MEMSET => {
                    let m = &*(record as *const sys::CUpti_ActivityMemset5);
                    let payload = Payload {
                        duration_ns: m.end.saturating_sub(m.start),
                        bytes: m.bytes,
                        ..Default::default()
                    };
                    (Kind::Fill, m.correlationId, m.deviceId, payload)
                }
                _ => continue,
            };
            #[cfg(feature = "otlp")]
            agent
                .usage()
                .add(device_id, kind, payload.duration_ns, payload.bytes);
            // Work of calls not kept is dropped: its launch sent no stack
            let Some(weight) = agent.sampling().weight(correlation_id) else {
                continue;
            };
            log::debug!(
                "{kind:?}: {} (correlation {correlation_id}) {} ns, {} bytes, device {device_id}, weight {weight}",
                String::from_utf8_lossy(&payload.name),
                payload.duration_ns,
                payload.bytes,
            );
            // Every event names its GPU, so the profiler needs no state for it
            let payload = match agent.device(device_id) {
                Some(device) => {
                    let (gpu_parent, gpu_instance) = device
                        .mig
                        .map(|mig| (mig.parent, Some(mig.gpu_instance)))
                        .unwrap_or_default();
                    Payload {
                        gpu: device.uuid,
                        gpu_name: device.name,
                        gpu_parent,
                        gpu_instance,
                        ..payload
                    }
                }
                None => payload,
            };
            probes::event(&Event::work(kind, correlation_id.into(), weight, payload));
            delivered += 1;
        }
        agent.on_work_delivered(delivered);
    }
    libc::free(buffer as *mut c_void);
}

// Deliver records still sitting in CUPTI's buffers
extern "C" fn flush_at_exit() {
    if let Some(agent) = Agent::get().filter(|agent| !agent.forked()) {
        let _ = agent
            .cupti()
            .activity_flush_all(sys::CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
        #[cfg(feature = "otlp")]
        crate::metrics::shutdown();
    }
}
