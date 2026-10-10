//! Hand-written mirror of the CUPTI headers we use (CUDA 13).
//! Names match the C headers exactly. No logic here.
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]

use std::ffi::{c_char, c_void};

// cuda.h
pub type CUcontext = *mut c_void;

// cupti_result.h
pub type CUptiResult = i32;
pub const CUPTI_SUCCESS: CUptiResult = 0;

// cupti_callbacks.h
pub type CUpti_CallbackDomain = u32;
pub const CUPTI_CB_DOMAIN_DRIVER_API: CUpti_CallbackDomain = 1;

pub type CUpti_CallbackId = u32;
pub type CUpti_SubscriberHandle = *mut c_void;

pub type CUpti_ApiCallbackSite = u32;
pub const CUPTI_API_ENTER: CUpti_ApiCallbackSite = 0;

// Complete struct
#[repr(C)]
pub struct CUpti_CallbackData {
    pub callbackSite: CUpti_ApiCallbackSite,
    pub functionName: *const c_char,
    pub functionParams: *const c_void,
    pub functionReturnValue: *mut c_void,
    pub symbolName: *const c_char,
    pub context: CUcontext,
    pub contextUid: u32,
    pub correlationData: *mut u64,
    pub correlationId: u32,
}

pub type CUpti_CallbackFunc = unsafe extern "C" fn(
    userdata: *mut c_void,
    domain: CUpti_CallbackDomain,
    cbid: CUpti_CallbackId,
    cbdata: *const c_void,
);

// cupti_driver_cbid.h
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel: CUpti_CallbackId = 307;

// Function pointer types for dlsym, named <function>_t
pub type cuptiGetVersion_t = unsafe extern "C" fn(version: *mut u32) -> CUptiResult;
pub type cuptiSubscribe_t = unsafe extern "C" fn(
    subscriber: *mut CUpti_SubscriberHandle,
    callback: CUpti_CallbackFunc,
    userdata: *mut c_void,
) -> CUptiResult;
pub type cuptiEnableCallback_t = unsafe extern "C" fn(
    enable: u32,
    subscriber: CUpti_SubscriberHandle,
    domain: CUpti_CallbackDomain,
    cbid: CUpti_CallbackId,
) -> CUptiResult;
