use std::ffi::{c_void, CStr};
use std::io::Write;

use crate::cupti::{sys, CuptiApi};
use crate::error::Result;

/// Reports every cuLaunchKernel through on_launch
pub fn start(cupti: &CuptiApi) -> Result<()> {
    let subscriber = cupti.subscribe(on_launch)?;
    cupti.enable_callback(
        subscriber,
        sys::CUPTI_CB_DOMAIN_DRIVER_API,
        sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
    )
}

// Called by CUPTI on enter and exit of cuLaunchKernel
unsafe extern "C" fn on_launch(
    _userdata: *mut c_void,
    _domain: sys::CUpti_CallbackDomain,
    _cbid: sys::CUpti_CallbackId,
    cbdata: *const c_void,
) {
    let data = &*(cbdata as *const sys::CUpti_CallbackData);
    if data.callbackSite != sys::CUPTI_API_ENTER || data.symbolName.is_null() {
        return;
    }
    let name = CStr::from_ptr(data.symbolName).to_string_lossy();
    let _ = writeln!(
        std::io::stderr(),
        "launch: {name} (correlation {})",
        data.correlationId
    );
}
