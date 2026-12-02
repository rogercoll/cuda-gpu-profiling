pub mod sys;

use std::ffi::CStr;

use crate::dl;
use crate::error::{Error, Result};

// CUPTI of the CUDA major versions whose records we read
const LIB_NAMES: [&CStr; 2] = [c"libcupti.so.13", c"libcupti.so.12"];

/// CUPTI functions resolved with dlsym, loaded once per process
#[allow(non_snake_case)]
pub struct CuptiApi {
    cuptiGetVersion: sys::cuptiGetVersion_t,
    cuptiSubscribe: sys::cuptiSubscribe_t,
    cuptiEnableCallback: sys::cuptiEnableCallback_t,
    cuptiActivityRegisterCallbacks: sys::cuptiActivityRegisterCallbacks_t,
    cuptiActivityEnable: sys::cuptiActivityEnable_t,
    cuptiActivityDisable: sys::cuptiActivityDisable_t,
    cuptiActivityGetNextRecord: sys::cuptiActivityGetNextRecord_t,
    cuptiActivityFlushAll: sys::cuptiActivityFlushAll_t,
}

impl CuptiApi {
    /// dlopens CUPTI and resolves the functions we use
    pub fn load() -> Result<Self> {
        // Never dlclose'd: CUPTI must stay loaded
        let handle = dl::open(&LIB_NAMES)?;
        unsafe {
            Ok(Self {
                cuptiGetVersion: dl::symbol(handle, c"cuptiGetVersion")?,
                cuptiSubscribe: dl::symbol(handle, c"cuptiSubscribe")?,
                cuptiEnableCallback: dl::symbol(handle, c"cuptiEnableCallback")?,
                cuptiActivityRegisterCallbacks: dl::symbol(
                    handle,
                    c"cuptiActivityRegisterCallbacks",
                )?,
                cuptiActivityEnable: dl::symbol(handle, c"cuptiActivityEnable")?,
                cuptiActivityDisable: dl::symbol(handle, c"cuptiActivityDisable")?,
                cuptiActivityGetNextRecord: dl::symbol(handle, c"cuptiActivityGetNextRecord")?,
                cuptiActivityFlushAll: dl::symbol(handle, c"cuptiActivityFlushAll")?,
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

    pub fn activity_disable(&self, kind: sys::CUpti_ActivityKind) -> Result<()> {
        check(
            unsafe { (self.cuptiActivityDisable)(kind) },
            "cuptiActivityDisable",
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
}

// Turns a CUptiResult into a Result
fn check(result: sys::CUptiResult, function: &'static str) -> Result<()> {
    match result {
        sys::CUPTI_SUCCESS => Ok(()),
        code => Err(Error::Cupti { function, code }),
    }
}
