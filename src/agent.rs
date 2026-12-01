use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::thread::{self, Thread};

use crate::cupti::{sys, CuptiApi};
use crate::device::{Device, Devices};
use crate::error::{Error, Result};
use crate::{activity, callback, probes};

static AGENT: OnceLock<Agent> = OnceLock::new();

/// Runs inside the CUDA process: wires CUPTI to our launch and activity logic
pub struct Agent {
    cupti: CuptiApi,
    devices: Devices,
    // Launched work (kernels, copies, fills) whose record hasn't been delivered
    pending_work: AtomicU64,
    // CUPTI records GPU work: a profiler is attached
    tracing: AtomicBool,
    // Turns tracing on and off when woken
    follower: OnceLock<Thread>,
}

impl Agent {
    /// Loads CUPTI and stores the process-wide agent
    pub fn init() -> Result<&'static Agent> {
        let agent = Agent {
            cupti: CuptiApi::load()?,
            devices: Devices::load()?,
            pending_work: AtomicU64::new(0),
            tracing: AtomicBool::new(false),
            follower: OnceLock::new(),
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

    /// The GPU with this CUDA ordinal, as the activity records name it
    pub fn device(&self, ordinal: u32) -> Option<Device> {
        self.devices.get(ordinal)
    }

    /// Starts launch and activity tracing
    pub fn start(&self) -> Result<()> {
        // Outside the macro: disabled log levels skip evaluating arguments
        let version = self.cupti.version()?;
        log::info!("cupti api version {version}");
        // driver API callbacks: kernel launches and GPU syncs
        callback::start(&self.cupti)?;
        // asynchronous GPU kernel activity
        activity::start(&self.cupti)?;
        // Not on the app's threads: turning tracing off can take seconds
        let follower = thread::Builder::new()
            .name("cudaprofiling".into())
            .spawn(|| loop {
                thread::park();
                if let Some(agent) = Agent::get() {
                    agent.follow_profiler();
                }
            })
            .map_err(Error::Thread)?;
        let _ = self.follower.set(follower.thread().clone());
        Ok(())
    }

    /// Called on every CUDA call we handle: wakes the follower when a
    /// profiler attached or left, so tracing follows without polling
    pub fn check_profiler(&self) {
        if probes::attached() != self.tracing() {
            if let Some(follower) = self.follower.get() {
                follower.unpark();
            }
        }
    }

    /// Whether a profiler is attached and CUPTI records the GPU work, so a
    /// launch's work will be reported
    pub fn tracing(&self) -> bool {
        self.tracing.load(Ordering::Relaxed)
    }

    // Records GPU work only while a profiler is attached: costs nothing
    // without one, and work never arrives without the stack of its launch
    fn follow_profiler(&self) {
        let attached = probes::attached();
        if attached == self.tracing() {
            return;
        }
        let toggled = if attached {
            activity::enable(&self.cupti)
        } else {
            // Launches stop before CUPTI does
            self.tracing.store(false, Ordering::Relaxed);
            activity::disable(&self.cupti)
        };
        match toggled {
            Ok(()) => {
                self.tracing.store(attached, Ordering::Relaxed);
                log::info!(
                    "profiler {}",
                    if attached { "attached" } else { "detached" }
                );
            }
            Err(e) => log::warn!("following the profiler: {e}"),
        }
    }

    /// GPU work was launched, so a later sync has something to flush
    pub fn on_launch(&self) {
        self.pending_work.fetch_add(1, Ordering::Relaxed);
    }

    /// CUPTI delivered `count` records of work
    pub fn on_work_delivered(&self, count: u64) {
        // Saturating: one launch can yield several records (e.g. graphs)
        let _ = self
            .pending_work
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(count))
            });
    }

    /// The app finished waiting for the GPU: deliver finished records.
    // TODO: this flushes on every sync while records are pending. If
    // flushing shows up in measurements, batch it (e.g. every N syncs,
    // configured in init()).
    pub fn on_sync(&self) {
        if self.pending_work.load(Ordering::Relaxed) > 0 {
            let _ = self.cupti.activity_flush_all(sys::CUPTI_ACTIVITY_FLAG_NONE);
        }
    }
}
