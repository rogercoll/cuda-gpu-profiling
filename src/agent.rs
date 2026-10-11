use std::io::Write;

use crate::cupti::CuptiApi;
use crate::error::Result;
use crate::{activity, launch};

/// Runs inside the CUDA process: wires CUPTI to our launch and activity logic
pub struct Agent {
    cupti: &'static CuptiApi,
}

impl Agent {
    /// Loads CUPTI
    pub fn new() -> Result<Self> {
        Ok(Self {
            cupti: CuptiApi::get()?,
        })
    }

    /// Starts launch and activity tracing
    pub fn start(&self) -> Result<()> {
        let _ = writeln!(
            std::io::stderr(),
            "cupti api version {}",
            self.cupti.version()?
        );
        // synchronous CPU kernel launches
        launch::start(self.cupti)?;
        // asynchronous GPU kernel activity
        activity::start(self.cupti)
    }
}
