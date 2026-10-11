pub mod sys;

use std::ffi::{c_void, CStr};

use crate::error::{Error, Result};

// .13 pins the CUDA major version
const LIB_NAME: &CStr = c"libcupti.so.13";

/// CUPTI functions resolved with dlsym, loaded once per process
#[allow(non_snake_case)]
pub struct CuptiApi {
    cuptiGetVersion: sys::cuptiGetVersion_t,
    cuptiSubscribe: sys::cuptiSubscribe_t,
    cuptiEnableCallback: sys::cuptiEnableCallback_t,
    cuptiActivityRegisterCallbacks: sys::cuptiActivityRegisterCallbacks_t,
    cuptiActivityEnable: sys::cuptiActivityEnable_t,
    cuptiActivityGetNextRecord: sys::cuptiActivityGetNextRecord_t,
    cuptiActivityFlushAll: sys::cuptiActivityFlushAll_t,
    cuptiActivityRegisterTimestampCallback: sys::cuptiActivityRegisterTimestampCallback_t,
}

impl CuptiApi {
    /// dlopens CUPTI and resolves the functions we use
    pub fn load() -> Result<Self> {
        let handle = open()?;
        unsafe {
            Ok(Self {
                cuptiGetVersion: symbol(handle, c"cuptiGetVersion")?,
                cuptiSubscribe: symbol(handle, c"cuptiSubscribe")?,
                cuptiEnableCallback: symbol(handle, c"cuptiEnableCallback")?,
                cuptiActivityRegisterCallbacks: symbol(handle, c"cuptiActivityRegisterCallbacks")?,
                cuptiActivityEnable: symbol(handle, c"cuptiActivityEnable")?,
                cuptiActivityGetNextRecord: symbol(handle, c"cuptiActivityGetNextRecord")?,
                cuptiActivityFlushAll: symbol(handle, c"cuptiActivityFlushAll")?,
                cuptiActivityRegisterTimestampCallback: symbol(
                    handle,
                    c"cuptiActivityRegisterTimestampCallback",
                )?,
            })
        }
    }

    pub fn version(&self) -> Result<u32> {
        let mut v = 0;
        check(unsafe { (self.cuptiGetVersion)(&mut v) }, "cuptiGetVersion")?;
        Ok(v)
    }

    pub fn subscribe(
        &self,
        callback: sys::CUpti_CallbackFunc,
    ) -> Result<sys::CUpti_SubscriberHandle> {
        let mut subscriber = std::ptr::null_mut();
        check(
            unsafe { (self.cuptiSubscribe)(&mut subscriber, callback, std::ptr::null_mut()) },
            "cuptiSubscribe",
        )?;
        Ok(subscriber)
    }

    pub fn enable_callback(
        &self,
        subscriber: sys::CUpti_SubscriberHandle,
        domain: sys::CUpti_CallbackDomain,
        cbid: sys::CUpti_CallbackId,
    ) -> Result<()> {
        check(
            unsafe { (self.cuptiEnableCallback)(1, subscriber, domain, cbid) },
            "cuptiEnableCallback",
        )
    }

    pub fn activity_register_callbacks(
        &self,
        request: sys::CUpti_BuffersCallbackRequestFunc,
        complete: sys::CUpti_BuffersCallbackCompleteFunc,
    ) -> Result<()> {
        check(
            unsafe { (self.cuptiActivityRegisterCallbacks)(request, complete) },
            "cuptiActivityRegisterCallbacks",
        )
    }

    pub fn activity_enable(&self, kind: sys::CUpti_ActivityKind) -> Result<()> {
        check(
            unsafe { (self.cuptiActivityEnable)(kind) },
            "cuptiActivityEnable",
        )
    }

    /// Moves `record` to the next record in `buffer` (start with null).
    /// Returns false when there are no more.
    pub unsafe fn activity_next_record(
        &self,
        buffer: *mut u8,
        valid_size: usize,
        record: &mut *mut sys::CUpti_Activity,
    ) -> bool {
        (self.cuptiActivityGetNextRecord)(buffer, valid_size, record) == sys::CUPTI_SUCCESS
    }

    pub fn activity_flush_all(&self, flag: sys::CUpti_ActivityFlag) -> Result<()> {
        check(
            unsafe { (self.cuptiActivityFlushAll)(flag) },
            "cuptiActivityFlushAll",
        )
    }

    pub fn activity_register_timestamp_callback(
        &self,
        callback: sys::CUpti_TimestampCallbackFunc,
    ) -> Result<()> {
        check(
            unsafe { (self.cuptiActivityRegisterTimestampCallback)(callback) },
            "cuptiActivityRegisterTimestampCallback",
        )
    }
}

// Never dlclose'd: CUPTI must stay loaded
fn open() -> Result<*mut c_void> {
    unsafe {
        // Reuse it if the app already loaded CUPTI
        let mut handle = libc::dlopen(LIB_NAME.as_ptr(), libc::RTLD_NOLOAD | libc::RTLD_LAZY);
        if handle.is_null() {
            // Search LD_LIBRARY_PATH and system paths
            handle = libc::dlopen(LIB_NAME.as_ptr(), libc::RTLD_LOCAL | libc::RTLD_LAZY);
        }
        if handle.is_null() {
            return Err(Error::Load(last_error()));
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
unsafe fn symbol<T>(handle: *mut c_void, name: &CStr) -> Result<T> {
    let sym = libc::dlsym(handle, name.as_ptr());
    if sym.is_null() {
        return Err(Error::Symbol {
            name: name.to_string_lossy().into_owned(),
            reason: last_error(),
        });
    }
    Ok(std::mem::transmute_copy(&sym))
}

// Turns a CUptiResult into a Result
fn check(result: sys::CUptiResult, function: &'static str) -> Result<()> {
    match result {
        sys::CUPTI_SUCCESS => Ok(()),
        code => Err(Error::Cupti { function, code }),
    }
}
