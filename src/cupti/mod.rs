mod sys;

use std::ffi::{c_void, CStr};
use std::io::Write;
use std::sync::OnceLock;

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
        check(
            subscribe(&mut subscriber, on_callback, std::ptr::null_mut()),
            "cuptiSubscribe",
        )?;
        check(
            enable_callback(
                1,
                subscriber,
                sys::CUPTI_CB_DOMAIN_DRIVER_API,
                sys::CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
            ),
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
    let _ = writeln!(
        std::io::stderr(),
        "launch: {name} (correlation {})",
        data.correlationId
    );
}

// Small on purpose: ~500 kernel records each, so buffers fill and
// come back sooner
const BUFFER_SIZE: usize = 128 * 1024;

// Used from callbacks, which get no state from us
static ACTIVITY_GET_NEXT_RECORD: OnceLock<sys::cuptiActivityGetNextRecord_t> = OnceLock::new();
static ACTIVITY_FLUSH_ALL: OnceLock<sys::cuptiActivityFlushAll_t> = OnceLock::new();

pub fn enable_activity() -> Result<(), String> {
    let handle = open()?;
    unsafe {
        let register: sys::cuptiActivityRegisterCallbacks_t =
            symbol(handle, c"cuptiActivityRegisterCallbacks")?;
        let enable: sys::cuptiActivityEnable_t = symbol(handle, c"cuptiActivityEnable")?;
        let _ = ACTIVITY_GET_NEXT_RECORD.set(symbol(handle, c"cuptiActivityGetNextRecord")?);
        let _ = ACTIVITY_FLUSH_ALL.set(symbol(handle, c"cuptiActivityFlushAll")?);

        // Callbacks must be registered before enabling a kind
        check(
            register(on_buffer_request, on_buffer_complete),
            "cuptiActivityRegisterCallbacks",
        )?;
        check(
            enable(sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL),
            "cuptiActivityEnable",
        )?;
        libc::atexit(flush_at_exit);
    }
    Ok(())
}

// CUPTI asks for an empty buffer
unsafe extern "C" fn on_buffer_request(
    buffer: *mut *mut u8,
    size: *mut usize,
    max_records: *mut usize,
) {
    // malloc is 16-byte aligned; CUPTI needs 8
    *buffer = libc::malloc(BUFFER_SIZE) as *mut u8;
    *size = if (*buffer).is_null() { 0 } else { BUFFER_SIZE };
    *max_records = 0; // as many as fit
}

// CUPTI returns a buffer with valid_size bytes of records
unsafe extern "C" fn on_buffer_complete(
    _context: sys::CUcontext,
    _stream_id: u32,
    buffer: *mut u8,
    _size: usize,
    valid_size: usize,
) {
    if let Some(next) = ACTIVITY_GET_NEXT_RECORD.get() {
        let mut record: *mut sys::CUpti_Activity = std::ptr::null_mut();
        // Non-success means no more records
        while next(buffer, valid_size, &mut record) == sys::CUPTI_SUCCESS {
            print_record(record);
        }
    }
    libc::free(buffer as *mut c_void);
}

unsafe fn print_record(record: *const sys::CUpti_Activity) {
    if (*record).kind != sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL {
        return;
    }
    let k = &*(record as *const sys::CUpti_ActivityKernel13);
    let name = if k.name.is_null() {
        "?".into()
    } else {
        CStr::from_ptr(k.name).to_string_lossy()
    };
    let _ = writeln!(
        std::io::stderr(),
        "kernel: {name} (correlation {}) {} ns, device {} stream {}",
        k.correlationId,
        k.end.saturating_sub(k.start),
        k.deviceId,
        k.streamId
    );
}

// Deliver records still sitting in CUPTI's buffers
extern "C" fn flush_at_exit() {
    if let Some(flush) = ACTIVITY_FLUSH_ALL.get() {
        unsafe { flush(sys::CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) };
    }
}
