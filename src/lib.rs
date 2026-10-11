use std::io::Write;

mod cupti;

/// Called by the CUDA driver after it loads this library through
/// `CUDA_INJECTION64_PATH`. The name and signature are fixed by the driver.
/// Returning 1 means success.
#[no_mangle]
#[allow(non_snake_case)]
pub extern "C" fn InitializeInjection() -> i32 {
    // writeln! instead of eprintln!: eprintln! panics if stderr is closed,
    // and with panic = "abort" that would kill the host application.
    let _ = writeln!(std::io::stderr(), "agent loaded");
    match cupti::version() {
        Ok(v) => {
            let _ = writeln!(std::io::stderr(), "cupti api version {v}");
        }
        Err(e) => {
            let _ = writeln!(std::io::stderr(), "cupti: {e}");
        }
    }
    if let Err(e) = cupti::subscribe() {
        let _ = writeln!(std::io::stderr(), "cupti: {e}");
    }
    if let Err(e) = cupti::enable_activity() {
        let _ = writeln!(std::io::stderr(), "cupti: {e}");
    }
    1
}
