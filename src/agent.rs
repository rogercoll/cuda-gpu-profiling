use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::cupti::{sys, CuptiApi};
use crate::error::Result;
use crate::{activity, callback};

static AGENT: OnceLock<Agent> = OnceLock::new();

/// Runs inside the CUDA process: wires CUPTI to our launch and activity logic
pub struct Agent {
    cupti: CuptiApi,
    // Launched kernels whose activity record hasn't been delivered yet
    pending_kernels: AtomicU64,
}

impl Agent {
    /// Loads CUPTI and stores the process-wide agent
    pub fn init() -> Result<&'static Agent> {
        let agent = Agent {
            cupti: CuptiApi::load()?,
            pending_kernels: AtomicU64::new(0),
        };
        Ok(AGENT.get_or_init(|| agent))
    }

    /// The agent, for C callbacks that can't receive it as an argument
    pub fn get() -> Option<&'static Agent> {
        AGENT.get()
    }

    /// CUPTI, for callbacks that reach it through the agent
    pub fn cupti(&self) -> &CuptiApi {
        &self.cupti
    }

    /// Starts launch and activity tracing
    pub fn start(&self) -> Result<()> {
        // Outside the macro: disabled log levels skip evaluating arguments
        let version = self.cupti.version()?;
        log::info!("cupti api version {version}");
        // driver API callbacks: kernel launches and GPU syncs
        callback::start(&self.cupti)?;
        // asynchronous GPU kernel activity
        activity::start(&self.cupti)
    }

    /// A kernel was launched, so a later sync has something to flush
    pub fn on_launch(&self) {
        self.pending_kernels.fetch_add(1, Ordering::Relaxed);
    }

    /// CUPTI delivered `count` kernel records
    pub fn on_kernels_delivered(&self, count: u64) {
        // Saturating: one launch can yield several records (e.g. graphs)
        let _ = self
            .pending_kernels
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(count))
            });
    }

    /// The app finished waiting for the GPU: deliver finished records.
    // TODO: this flushes on every sync while kernel records are pending. If
    // flushing shows up in measurements, batch it (e.g. every N syncs,
    // configured in init()).
    pub fn on_sync(&self) {
        if self.pending_kernels.load(Ordering::Relaxed) > 0 {
            let _ = self.cupti.activity_flush_all(sys::CUPTI_ACTIVITY_FLAG_NONE);
        }
    }
}
