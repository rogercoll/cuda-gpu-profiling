//! Hand-written mirror of the CUPTI headers we use (CUDA 12 and 13).
//! Names match the CUDA 13 headers. The fields we read are at the same
//! offsets in CUDA 12's older record versions (Kernel9, Memcpy5/6, Memset4).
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
pub const CUPTI_API_EXIT: CUpti_ApiCallbackSite = 1;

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

// cupti_driver_cbid.h: NVIDIA only appends IDs, so they hold across versions
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize: CUpti_CallbackId = 17;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunch: CUpti_CallbackId = 115;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchGrid: CUpti_CallbackId = 116;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchGridAsync: CUpti_CallbackId = 117;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize: CUpti_CallbackId = 121;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize: CUpti_CallbackId = 126;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel: CUpti_CallbackId = 307;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz: CUpti_CallbackId = 440;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz: CUpti_CallbackId = 442;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel: CUpti_CallbackId = 477;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz: CUpti_CallbackId = 478;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernelMultiDevice: CUpti_CallbackId = 480;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch: CUpti_CallbackId = 514;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz: CUpti_CallbackId = 515;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx: CUpti_CallbackId = 652;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: CUpti_CallbackId = 653;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2: CUpti_CallbackId = 800;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async: CUpti_CallbackId = 216;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async: CUpti_CallbackId = 218;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async: CUpti_CallbackId = 220;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2: CUpti_CallbackId = 249;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2: CUpti_CallbackId = 250;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2: CUpti_CallbackId = 251;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2: CUpti_CallbackId = 276;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2: CUpti_CallbackId = 277;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2: CUpti_CallbackId = 278;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2: CUpti_CallbackId = 279;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2: CUpti_CallbackId = 280;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2: CUpti_CallbackId = 281;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy: CUpti_CallbackId = 305;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync: CUpti_CallbackId = 306;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds: CUpti_CallbackId = 397;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds: CUpti_CallbackId = 398;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2_ptds: CUpti_CallbackId = 399;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy_ptds: CUpti_CallbackId = 408;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2_ptds: CUpti_CallbackId = 411;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2_ptds: CUpti_CallbackId = 412;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2_ptds: CUpti_CallbackId = 413;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz: CUpti_CallbackId = 418;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz: CUpti_CallbackId = 421;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz: CUpti_CallbackId = 422;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz: CUpti_CallbackId = 423;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async_ptsz: CUpti_CallbackId = 428;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async_ptsz: CUpti_CallbackId = 429;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async_ptsz: CUpti_CallbackId = 430;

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

// cupti_activity.h
pub type CUpti_ActivityKind = u32;
pub const CUPTI_ACTIVITY_KIND_MEMCPY: CUpti_ActivityKind = 1;
pub const CUPTI_ACTIVITY_KIND_MEMSET: CUpti_ActivityKind = 2;
pub const CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: CUpti_ActivityKind = 10;

pub type CUpti_ActivityMemcpyKind = u8;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: CUpti_ActivityMemcpyKind = 1;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: CUpti_ActivityMemcpyKind = 2;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_HTOA: CUpti_ActivityMemcpyKind = 3;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_ATOH: CUpti_ActivityMemcpyKind = 4;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_ATOA: CUpti_ActivityMemcpyKind = 5;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_ATOD: CUpti_ActivityMemcpyKind = 6;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_DTOA: CUpti_ActivityMemcpyKind = 7;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: CUpti_ActivityMemcpyKind = 8;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: CUpti_ActivityMemcpyKind = 9;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: CUpti_ActivityMemcpyKind = 10;

// Prefix up to correlationId
#[repr(C)]
pub struct CUpti_ActivityMemcpy7 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: CUpti_ActivityMemcpyKind,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
}

// Prefix up to correlationId
#[repr(C)]
pub struct CUpti_ActivityMemset5 {
    pub kind: CUpti_ActivityKind,
    pub value: u32,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
}

pub type CUpti_ActivityFlag = u32;
pub const CUPTI_ACTIVITY_FLAG_NONE: CUpti_ActivityFlag = 0;
pub const CUPTI_ACTIVITY_FLAG_FLUSH_FORCED: CUpti_ActivityFlag = 1;

// Common header of every activity record
#[repr(C)]
pub struct CUpti_Activity {
    pub kind: CUpti_ActivityKind,
}

// Prefix up to `name`; all fields are naturally aligned, so repr(C)
// matches the header's packed layout
#[repr(C)]
pub struct CUpti_ActivityKernel13 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: u8,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: u32,
    pub partitionedGlobalCacheExecuted: u32,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const c_char,
}

// Offsets from the C headers of CUDA 12.4, 12.9 and 13.4
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(CUpti_CallbackData, symbolName) == 32);
    assert!(offset_of!(CUpti_CallbackData, correlationId) == 64);
    assert!(offset_of!(CUpti_ActivityKernel13, start) == 16);
    assert!(offset_of!(CUpti_ActivityKernel13, end) == 24);
    assert!(offset_of!(CUpti_ActivityKernel13, deviceId) == 40);
    assert!(offset_of!(CUpti_ActivityKernel13, correlationId) == 92);
    assert!(offset_of!(CUpti_ActivityKernel13, name) == 104);
    assert!(offset_of!(CUpti_ActivityMemcpy7, copyKind) == 4);
    assert!(offset_of!(CUpti_ActivityMemcpy7, bytes) == 8);
    assert!(offset_of!(CUpti_ActivityMemcpy7, start) == 16);
    assert!(offset_of!(CUpti_ActivityMemcpy7, end) == 24);
    assert!(offset_of!(CUpti_ActivityMemcpy7, deviceId) == 32);
    assert!(offset_of!(CUpti_ActivityMemcpy7, correlationId) == 44);
    assert!(offset_of!(CUpti_ActivityMemset5, bytes) == 8);
    assert!(offset_of!(CUpti_ActivityMemset5, start) == 16);
    assert!(offset_of!(CUpti_ActivityMemset5, end) == 24);
    assert!(offset_of!(CUpti_ActivityMemset5, deviceId) == 32);
    assert!(offset_of!(CUpti_ActivityMemset5, correlationId) == 44);
};

pub type CUpti_BuffersCallbackRequestFunc =
    unsafe extern "C" fn(buffer: *mut *mut u8, size: *mut usize, maxNumRecords: *mut usize);
pub type CUpti_BuffersCallbackCompleteFunc = unsafe extern "C" fn(
    context: CUcontext,
    streamId: u32,
    buffer: *mut u8,
    size: usize,
    validSize: usize,
);

pub type cuptiActivityRegisterCallbacks_t = unsafe extern "C" fn(
    funcBufferRequested: CUpti_BuffersCallbackRequestFunc,
    funcBufferCompleted: CUpti_BuffersCallbackCompleteFunc,
) -> CUptiResult;
pub type cuptiActivityEnable_t = unsafe extern "C" fn(kind: CUpti_ActivityKind) -> CUptiResult;
pub type cuptiActivityDisable_t = unsafe extern "C" fn(kind: CUpti_ActivityKind) -> CUptiResult;
pub type cuptiActivityGetNextRecord_t = unsafe extern "C" fn(
    buffer: *mut u8,
    validBufferSizeBytes: usize,
    record: *mut *mut CUpti_Activity,
) -> CUptiResult;
pub type cuptiActivityFlushAll_t = unsafe extern "C" fn(flag: u32) -> CUptiResult;
