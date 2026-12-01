//! Libraries loaded at runtime: CUPTI and the CUDA driver are not linked,
//! the driver loads the agent into processes that already have them.

use std::ffi::{c_void, CStr};

use crate::error::{Error, Result};

/// The loaded library `name`, reusing it if the process already has it
pub fn open(name: &CStr) -> Result<*mut c_void> {
    unsafe {
        let mut handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOLOAD | libc::RTLD_LAZY);
        if handle.is_null() {
            // Search LD_LIBRARY_PATH and system paths
            handle = libc::dlopen(name.as_ptr(), libc::RTLD_LOCAL | libc::RTLD_LAZY);
        }
        if handle.is_null() {
            return Err(Error::Load(last_error()));
        }
        Ok(handle)
    }
}

/// dlsym + cast to a typed fn pointer
///
/// # Safety
/// `T` must be the function pointer type of `name`.
pub unsafe fn symbol<T>(handle: *mut c_void, name: &CStr) -> Result<T> {
    let sym = libc::dlsym(handle, name.as_ptr());
    if sym.is_null() {
        return Err(Error::Symbol {
            name: name.to_string_lossy().into_owned(),
            reason: last_error(),
        });
    }
    Ok(std::mem::transmute_copy(&sym))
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
