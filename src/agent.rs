use std::io::Write;

use crate::cupti::CuptiApi;
use crate::{activity, launch};

/// Runs inside the CUDA process: wires CUPTI to our launch and activity logic
pub struct Agent {
    cupti: &'static CuptiApi,
}

impl Agent {
    /// Loads CUPTI
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            cupti: CuptiApi::get()?,
        })
    }

    /// Starts launch and activity tracing
    pub fn start(&self) -> Result<(), String> {
        let _ = writeln!(
            std::io::stderr(),
            "cupti api version {}",
            self.cupti.version()?
        );
        launch::start(self.cupti)?;
        activity::start(self.cupti)
    }
}
