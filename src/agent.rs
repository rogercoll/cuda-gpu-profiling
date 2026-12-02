use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::thread::{self, Thread};
use std::time::Duration;

use crate::cupti::{sys, CuptiApi};
use crate::device::{Device, Devices};
use crate::error::{Error, Result};
use crate::event::{Event, Kind};
#[cfg(feature = "otlp")]
use crate::metrics::GpuUsage;
use crate::sampling::{Call, Sampling};
use crate::{activity, callback, probes};

// Well under the 10 s the profiler keeps a launch waiting for its work
const FLUSH_EVERY: Duration = Duration::from_secs(1);

static AGENT: OnceLock<Agent> = OnceLock::new();

/// Runs inside the CUDA process: wires CUPTI to our launch and activity logic
pub struct Agent {
    cupti: CuptiApi,
    devices: Devices,
    sampling: Sampling,
    #[cfg(feature = "otlp")]
    usage: GpuUsage,
    // Launched work (kernels, copies, fills) whose record hasn't been delivered
    pending_work: AtomicU64,
    // CUPTI records GPU work: a profiler is attached
    tracing: AtomicBool,
    // Following the profiler failed: retrying would run on every CUDA call
    given_up: AtomicBool,
    // The process that loaded the agent, to tell forked children apart
    pid: u32,
    // Turns tracing on and off when woken
    follower: OnceLock<Thread>,
}

impl Agent {
    /// Loads CUPTI and stores the process-wide agent
    pub fn init(sampling: Sampling) -> Result<&'static Agent> {
        let agent = Agent {
            cupti: CuptiApi::load()?,
            devices: Devices::load()?,
            sampling,
            #[cfg(feature = "otlp")]
            usage: GpuUsage::default(),
            pending_work: AtomicU64::new(0),
            tracing: AtomicBool::new(false),
            given_up: AtomicBool::new(false),
            pid: std::process::id(),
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

    /// Which calls are reported, and the weight of their work
    pub(crate) fn sampling(&self) -> &Sampling {
        &self.sampling
    }

    /// Exact GPU usage of the process, counted from every record
    #[cfg(feature = "otlp")]
    pub(crate) fn usage(&self) -> &GpuUsage {
        &self.usage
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
        // Not on the app's threads: turning tracing off can take seconds. While
        // tracing, it also hands records over every FLUSH_EVERY, for apps that
        // poll the GPU instead of waiting for it
        let follower = thread::Builder::new()
            .name("cudaprofiling".into())
            .spawn(|| loop {
                match Agent::get() {
                    Some(agent) if agent.tracing() => {
                        thread::park_timeout(FLUSH_EVERY);
                        agent.flush();
                    }
                    _ => thread::park(),
                }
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
        if probes::attached() != self.tracing() && !self.given_up.load(Ordering::Relaxed) {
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
            Err(e) => {
                // Leave CUPTI as without a profiler, e.g. kernels recorded
                // but copies not, and stop: GPU profiling is off for good
                self.given_up.store(true, Ordering::Relaxed);
                self.tracing.store(false, Ordering::Relaxed);
                let _ = activity::disable(&self.cupti);
                log::warn!("GPU profiling off for this process: {e}");
            }
        }
    }

    /// Whether this is a child forked after the agent loaded: it has the
    /// agent's exit handler but none of CUPTI's threads
    pub fn forked(&self) -> bool {
        std::process::id() != self.pid
    }

    /// A CUDA call started GPU work: reported if a profiler is attached and
    /// sampling keeps it, with the stack of the launching thread
    pub(crate) fn on_launch(&self, call: Call<'_>, correlation_id: u32) {
        if !self.tracing() {
            return;
        }
        // Calls not kept send nothing: no stack, and their work is dropped
        let Some(weight) = self.sampling.launch(call, correlation_id) else {
            return;
        };
        log::debug!("launch: correlation {correlation_id} weight {weight}");
        probes::event(&Event::new(Kind::Launch, correlation_id.into(), weight));
        // A later sync has something to flush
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

    /// Delivers finished records if work is pending: when the app waited for
    /// the GPU, and every FLUSH_EVERY while tracing
    // TODO: this flushes on every sync while records are pending. If
    // flushing shows up in measurements, batch it (e.g. every N syncs,
    // configured in init()).
    pub fn flush(&self) {
        if self.pending_work.load(Ordering::Relaxed) > 0 {
            let _ = self.cupti.activity_flush_all(sys::CUPTI_ACTIVITY_FLAG_NONE);
        }
    }
}
