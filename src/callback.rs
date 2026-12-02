use std::ffi::{c_void, CStr};

use crate::agent::Agent;
use crate::cupti::{sys, CuptiApi};
use crate::error::Result;
use crate::sampling::Call;

// Driver calls that launch a kernel. Runtime calls (cudaLaunchKernel, …) go
// through them with the same correlation ID. cuLaunchHostFunc runs on the CPU.
const KERNEL_CBIDS: [sys::CUpti_CallbackId; 10] = [
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunch,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchGrid,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchGridAsync,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernelMultiDevice,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
    sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
];

// Driver calls that launch a CUDA graph: one call, many kernels
const GRAPH_CBIDS: [sys::CUpti_CallbackId; 2] = [
    sys::CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
    sys::CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
];

// Driver calls that copy or fill memory: the ones the runtime's cudaMemcpy* and
// cudaMemset* use, also with per-thread default streams.
// shortcut: no 2D/3D, array, peer or batch copies; add them when an app uses them.
const MEMORY_CBIDS: [sys::CUpti_CallbackId; 28] = [
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpy,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpy_ptds,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2_ptds,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2_ptds,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2_ptds,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2_ptds,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async,
    sys::CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async_ptsz,
];

// Driver calls that return once the app's GPU work has finished
const SYNC_CBIDS: [sys::CUpti_CallbackId; 5] = [
    sys::CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize,
    sys::CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2,
    sys::CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
    sys::CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz,
    sys::CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize,
];

/// Subscribes once (CUPTI allows a single subscriber) and enables the
/// driver calls we handle
pub fn start(cupti: &CuptiApi) -> Result<()> {
    let subscriber = cupti.subscribe(on_driver_api)?;
    KERNEL_CBIDS
        .iter()
        .chain(&GRAPH_CBIDS)
        .chain(&MEMORY_CBIDS)
        .chain(&SYNC_CBIDS)
        .for_each(|&cbid| {
            // Older CUPTI lacks newer calls, e.g. cuCtxSynchronize_v2 before CUDA 13
            if let Err(e) = cupti.enable_callback(subscriber, sys::CUPTI_CB_DOMAIN_DRIVER_API, cbid)
            {
                log::debug!("driver call {cbid} not traced: {e}");
            }
        });
    Ok(())
}

// Called by CUPTI on enter and exit of every enabled driver call
unsafe extern "C" fn on_driver_api(
    _userdata: *mut c_void,
    _domain: sys::CUpti_CallbackDomain,
    cbid: sys::CUpti_CallbackId,
    cbdata: *const c_void,
) {
    let data = &*(cbdata as *const sys::CUpti_CallbackData);
    let Some(agent) = Agent::get() else {
        return;
    };
    agent.check_profiler();
    let id = data.correlationId;
    match data.callbackSite {
        sys::CUPTI_API_ENTER if KERNEL_CBIDS.contains(&cbid) => {
            let name = if data.symbolName.is_null() {
                &[][..]
            } else {
                CStr::from_ptr(data.symbolName).to_bytes()
            };
            agent.on_launch(Call::Kernel(name), id);
        }
        sys::CUPTI_API_ENTER if GRAPH_CBIDS.contains(&cbid) => agent.on_launch(Call::Graph, id),
        sys::CUPTI_API_ENTER if MEMORY_CBIDS.contains(&cbid) => agent.on_launch(Call::Memory, id),
        sys::CUPTI_API_EXIT if SYNC_CBIDS.contains(&cbid) => agent.on_sync(),
        _ => {}
    }
}
