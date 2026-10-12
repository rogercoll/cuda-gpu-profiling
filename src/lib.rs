mod activity;
mod agent;
mod callback;
mod cupti;
mod error;
mod probes;

use std::io::Write;

use agent::Agent;

/// Called by the CUDA driver after it loads this library through
/// `CUDA_INJECTION64_PATH`. The name and signature are fixed by the driver.
/// Returning 1 means success.
#[no_mangle]
#[allow(non_snake_case)]
pub extern "C" fn InitializeInjection() -> i32 {
    // writeln! instead of eprintln!: eprintln! panics if stderr is closed,
    // and with panic = "abort" that would kill the host application.
    let _ = writeln!(std::io::stderr(), "agent loaded");
    if let Err(e) = Agent::init().and_then(|agent| agent.start()) {
        let _ = writeln!(std::io::stderr(), "agent: {e}");
    }
    1
}
