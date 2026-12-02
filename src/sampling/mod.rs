//! Which CUDA calls are reported: a few per second of each kind, each kept
//! call standing for the ones left out, so totals stay right. Kernel launches
//! are sampled per kernel name, so a rare kernel is not sampled away among
//! frequent ones.

mod sampler;
mod weights;

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Instant, SystemTime};

use sampler::{Rng, Sampler};

// Kernels sampled apart; any further ones share one sampler
const MAX_KERNELS: usize = 1024;

/// What a CUDA call launches, as far as sampling is concerned
pub(crate) enum Call<'a> {
    /// A kernel launch, by kernel name
    Kernel(&'a [u8]),
    /// A CUDA graph launch: one call, many kernels
    Graph,
    /// A memory copy or fill
    Memory,
}

pub(crate) struct Sampling {
    // Kept calls per second; 0 keeps every call
    rate: u64,
    graph_rate: u64,
    // Launches come from any of the app's threads
    state: Mutex<State>,
}

struct State {
    rng: Rng,
    kernels: HashMap<Vec<u8>, Sampler>,
    other_kernels: Sampler,
    graphs: Sampler,
    memory: Sampler,
}

impl Sampling {
    /// Keeps about `rate` kernel launches per second per kernel and memory
    /// calls per second, and `graph_rate` graph launches per second. A rate
    /// of 0 keeps every call.
    pub(crate) fn new(rate: u64, graph_rate: u64) -> Self {
        let now = Instant::now();
        let seed = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
            ^ u64::from(std::process::id());
        Self {
            rate,
            graph_rate,
            state: Mutex::new(State {
                rng: Rng::new(seed),
                kernels: HashMap::new(),
                other_kernels: Sampler::new(now),
                graphs: Sampler::new(now),
                memory: Sampler::new(now),
            }),
        }
    }

    /// Decides whether the call is reported and remembers it for its work:
    /// its weight if kept, None if not
    pub(crate) fn launch(&self, call: Call<'_>, correlation_id: u32) -> Option<u32> {
        let rate = match call {
            Call::Graph => self.graph_rate,
            Call::Kernel(_) | Call::Memory => self.rate,
        };
        let weight = if rate == 0 {
            Some(1)
        } else {
            let mut state = self.state.lock().ok()?;
            let (now, random) = (Instant::now(), state.rng.next());
            state.sampler(call, now).weight(now, rate, random)
        };
        if let Some(weight) = weight {
            weights::keep(correlation_id, weight);
        }
        weight
    }

    /// The weight of the call whose work this is, None if it was not kept
    pub(crate) fn weight(&self, correlation_id: u32) -> Option<u32> {
        weights::weight(correlation_id)
    }
}

impl State {
    fn sampler(&mut self, call: Call<'_>, now: Instant) -> &mut Sampler {
        match call {
            Call::Graph => &mut self.graphs,
            Call::Memory => &mut self.memory,
            Call::Kernel(name) => {
                // A name is copied only the first time its kernel is launched
                if self.kernels.len() < MAX_KERNELS && !self.kernels.contains_key(name) {
                    self.kernels.insert(name.to_vec(), Sampler::new(now));
                }
                self.kernels
                    .get_mut(name)
                    .unwrap_or(&mut self.other_kernels)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The weight table is shared: each test uses its own correlation IDs

    #[test]
    fn rate_zero_keeps_every_call() {
        let sampling = Sampling::new(0, 0);
        for id in 1000..1100 {
            assert_eq!(sampling.launch(Call::Kernel(b"k"), id), Some(1));
            assert_eq!(sampling.weight(id), Some(1));
        }
    }

    #[test]
    fn a_rare_kernel_is_not_sampled_away() {
        let sampling = Sampling::new(200, 20);
        let mut frequent_weights = 0;
        for id in 2000..5000 {
            if id % 1000 == 0 {
                assert_eq!(sampling.launch(Call::Kernel(b"rare"), id), Some(1));
            } else if let Some(weight) = sampling.launch(Call::Kernel(b"frequent"), id) {
                frequent_weights = frequent_weights.max(weight);
            }
        }
        assert!(frequent_weights > 1, "frequent kernel not sampled down");
    }

    #[test]
    fn graphs_have_their_own_budget() {
        let sampling = Sampling::new(200, 20);
        for id in 10_000..13_000 {
            sampling.launch(Call::Kernel(b"k"), id);
        }
        assert_eq!(sampling.launch(Call::Graph, 13_000), Some(1));
    }

    #[test]
    fn work_finds_the_weight_of_its_kept_call() {
        let sampling = Sampling::new(200, 20);
        let mut kept = 0;
        for id in 20_000..23_000 {
            let weight = sampling.launch(Call::Memory, id);
            assert_eq!(sampling.weight(id), weight);
            kept += weight.is_some() as u32;
        }
        assert!(kept < 3_000, "every memory call kept");
    }
}
