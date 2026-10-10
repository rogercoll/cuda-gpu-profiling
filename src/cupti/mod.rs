mod sys;

use std::ffi::{c_void, CStr};
use std::io::Write;

// .13 pins the CUDA major version
const LIB_NAME: &CStr = c"libcupti.so.13";

// Never dlclose'd: CUPTI must stay loaded
fn open() -> Result<*mut c_void, String> {
    unsafe {
        // Reuse it if the app already loaded CUPTI
        let mut handle = libc::dlopen(LIB_NAME.as_ptr(), libc::RTLD_NOLOAD | libc::RTLD_LAZY);
        if handle.is_null() {
            // Search LD_LIBRARY_PATH and system paths
            handle = libc::dlopen(LIB_NAME.as_ptr(), libc::RTLD_LOCAL | libc::RTLD_LAZY);
        }
        if handle.is_null() {
            return Err(last_error());
        }
        Ok(handle)
    }
}

// Message of the last failed dl* call
fn last_error() -> String {
    unsafe {
        let msg = libc::dlerror();
        if msg.is_null() {
            return "unknown dl error".into();
        }
        CStr::from_ptr(msg).to_string_lossy().into_owned()
    }
}

// dlsym + cast to a typed fn pointer
unsafe fn symbol<T>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
    let sym = libc::dlsym(handle, name.as_ptr());
    if sym.is_null() {
        return Err(last_error());
    }
    Ok(std::mem::transmute_copy(&sym))
}

// Turns a CUptiResult into a Result
fn check(result: sys::CUptiResult, what: &str) -> Result<(), String> {
    match result {
        sys::CUPTI_SUCCESS => Ok(()),
        err => Err(format!("{what} failed: {err}")),
    }
}

pub fn version() -> Result<u32, String> {
    let handle = open()?;
    unsafe {
        let get_version: sys::cuptiGetVersion_t = symbol(handle, c"cuptiGetVersion")?;
        let mut v = 0;
        check(get_version(&mut v), "cuptiGetVersion")?;
        Ok(v)
    }
}

pub fn subscribe() -> Result<(), String> {
    let handle = open()?;
    unsafe {
        let subscribe: sys::cuptiSubscribe_t = symbol(handle, c"cuptiSubscribe")?;
        let enable_callback: sys::cuptiEnableCallback_t = symbol(handle, c"cuptiEnableCallback")?;

        let mut subscriber: sys::CUpti_SubscriberHandle = std::ptr::null_mut();
        check(subscribe(&mut subscriber, on_callback, std::ptr::null_mut()), "cuptiSubscribe")?;
        check(
            enable_callback(1, subscriber, sys::CUPTI_CB_DOMAIN_DRIVER_API, sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel),
            "cuptiEnableCallback",
        )?;
    }
    Ok(())
}

// Called by CUPTI on enter and exit of cuLaunchKernel
unsafe extern "C" fn on_callback(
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
    let _ = writeln!(std::io::stderr(), "launch: {name} (correlation {})", data.correlationId);
}
