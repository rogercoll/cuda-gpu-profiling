//! Libraries loaded at runtime: CUPTI and the CUDA driver are not linked,
//! the driver loads the agent into processes that already have them.

use std::ffi::{c_void, CStr};

use crate::error::{Error, Result};

/// The first of `names` the process already has, else the first that loads
pub fn open(names: &[&CStr]) -> Result<*mut c_void> {
    let first = |flags| {
        names
            .iter()
            .map(|name| unsafe { libc::dlopen(name.as_ptr(), flags) })
            .find(|handle| !handle.is_null())
    };
    // A second copy next to the application's would compete with it
    first(libc::RTLD_NOLOAD | libc::RTLD_LAZY)
        // Search LD_LIBRARY_PATH and system paths
        .or_else(|| first(libc::RTLD_LOCAL | libc::RTLD_LAZY))
        .ok_or_else(|| Error::Load(last_error()))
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
