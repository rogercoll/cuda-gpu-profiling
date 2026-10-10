use std::ffi::{c_char, c_void, CStr};
use std::io::Write;

// .13 pins the CUDA major version
const LIB_NAME: &CStr = c"libcupti.so.13";

// CUPTI_CB_DOMAIN_DRIVER_API
const DOMAIN_DRIVER_API: u32 = 1;
// CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel
const CBID_LAUNCH_KERNEL: u32 = 307;

// C: CUptiResult cuptiGetVersion(uint32_t *version)
type GetVersionFn = unsafe extern "C" fn(*mut u32) -> i32;
// C: void cb(void *userdata, CUpti_CallbackDomain, CUpti_CallbackId, const void *cbdata)
type CallbackFn = unsafe extern "C" fn(*mut c_void, u32, u32, *const c_void);
// C: CUptiResult cuptiSubscribe(CUpti_SubscriberHandle *, CUpti_CallbackFunc, void *userdata)
type SubscribeFn = unsafe extern "C" fn(*mut *mut c_void, CallbackFn, *mut c_void) -> i32;
// C: CUptiResult cuptiEnableCallback(uint32_t enable, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId)
type EnableCallbackFn = unsafe extern "C" fn(u32, *mut c_void, u32, u32) -> i32;

// CUpti_CallbackData up to the last field we read
#[repr(C)]
struct CallbackData {
    callback_site: u32, // 0 = enter, 1 = exit
    function_name: *const c_char,
    function_params: *const c_void,
    function_return_value: *const c_void,
    symbol_name: *const c_char, // kernel name, launches only
    context: *mut c_void,
    context_uid: u32,
    correlation_data: *mut u64,
    correlation_id: u32,
}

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

// 0 is CUPTI_SUCCESS
fn check(result: i32, what: &str) -> Result<(), String> {
    match result {
        0 => Ok(()),
        err => Err(format!("{what} failed: {err}")),
    }
}

pub fn version() -> Result<u32, String> {
    let handle = open()?;
    unsafe {
        let get_version: GetVersionFn = symbol(handle, c"cuptiGetVersion")?;
        let mut v = 0;
        check(get_version(&mut v), "cuptiGetVersion")?;
        Ok(v)
    }
}

pub fn subscribe() -> Result<(), String> {
    let handle = open()?;
    unsafe {
        let subscribe: SubscribeFn = symbol(handle, c"cuptiSubscribe")?;
        let enable_callback: EnableCallbackFn = symbol(handle, c"cuptiEnableCallback")?;

        let mut subscriber = std::ptr::null_mut();
        check(subscribe(&mut subscriber, on_callback, std::ptr::null_mut()), "cuptiSubscribe")?;
        check(enable_callback(1, subscriber, DOMAIN_DRIVER_API, CBID_LAUNCH_KERNEL), "cuptiEnableCallback")?;
    }
    Ok(())
}

// Called by CUPTI on enter and exit of cuLaunchKernel
unsafe extern "C" fn on_callback(_userdata: *mut c_void, _domain: u32, _cbid: u32, cbdata: *const c_void) {
    let data = &*(cbdata as *const CallbackData);
    if data.callback_site != 0 || data.symbol_name.is_null() {
        return;
    }
    let name = CStr::from_ptr(data.symbol_name).to_string_lossy();
    let _ = writeln!(std::io::stderr(), "launch: {name} (correlation {})", data.correlation_id);
}
