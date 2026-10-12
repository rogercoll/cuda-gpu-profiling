use std::ffi::{c_void, CStr};
use std::io::Write;

use crate::activity;
use crate::agent::Agent;
use crate::cupti::{sys, CuptiApi};
use crate::error::Result;
use crate::probes;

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
    let domain = sys::CUPTI_CB_DOMAIN_DRIVER_API;
    cupti.enable_callback(
        subscriber,
        domain,
        sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
    )?;
    for cbid in SYNC_CBIDS {
        cupti.enable_callback(subscriber, domain, cbid)?;
    }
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
    match (cbid, data.callbackSite) {
        (sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, sys::CUPTI_API_ENTER) => {
            if !data.symbolName.is_null() {
                let name = CStr::from_ptr(data.symbolName).to_string_lossy();
                let _ = writeln!(
                    std::io::stderr(),
                    "launch: {name} (correlation {}) at {}",
                    data.correlationId,
                    activity::monotonic_ns()
                );
            }
            probes::launch(data.correlationId);
            agent.on_launch();
        }
        (_, sys::CUPTI_API_EXIT) if SYNC_CBIDS.contains(&cbid) => agent.on_sync(),
        _ => {}
    }
}
