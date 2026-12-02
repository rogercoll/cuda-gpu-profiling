//! Unbiased sampling of one stream of calls: a call is kept with probability
//! 1/N and then stands for N calls, where N grows with the calls of the last
//! second. N depends only on earlier calls,
//! so the weights estimate the totals without bias, also while the rate
//! changes.

use std::time::{Duration, Instant};

const WINDOW: Duration = Duration::from_secs(1);

/// Recent call counts of one stream, e.g. the launches of one kernel
pub(super) struct Sampler {
    window_start: Instant,
    // Calls in the current and the previous one-second windows
    current: u64,
    previous: u64,
}

impl Sampler {
    pub(super) fn new(now: Instant) -> Self {
        Self {
            window_start: now,
            current: 0,
            previous: 0,
        }
    }

    /// The weight of the call at `now` if it is kept, aiming at `rate` kept
    /// calls per second. `random` is uniform over u64.
    pub(super) fn weight(&mut self, now: Instant, rate: u64, random: u64) -> Option<u32> {
        let mut elapsed = now.duration_since(self.window_start);
        if elapsed >= WINDOW {
            let adjacent = elapsed < 2 * WINDOW;
            self.previous = if adjacent { self.current } else { 0 };
            self.current = 0;
            self.window_start = if adjacent {
                self.window_start + WINDOW
            } else {
                now
            };
            elapsed = now.duration_since(self.window_start);
        }
        // The previous window counts for the part of it the last second covers
        let left = (WINDOW - elapsed).as_nanos() as u64;
        let recent = self.current + self.previous * left / WINDOW.as_nanos() as u64;
        self.current += 1;

        let period = recent / rate + 1;
        random
            .is_multiple_of(period)
            .then(|| period.min(u64::from(u32::MAX)) as u32)
    }
}

/// xorshift64*: fast, good enough for sampling, not for anything secret
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        // The state must not be 0
        Self(seed | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u64 = 100;

    // Calls at the given per-second rates, one phase after the other: how many
    // were made, kept, and what the kept weights add up to
    fn run(phases: &[(u64, u64)], seed: u64) -> (u64, u64, u64) {
        let start = Instant::now();
        let mut sampler = Sampler::new(start);
        let mut rng = Rng::new(seed);
        let (mut calls, mut kept, mut weights) = (0, 0, 0);
        let mut at = Duration::ZERO;
        for &(per_second, seconds) in phases {
            let step = Duration::from_secs(1) / per_second as u32;
            for _ in 0..per_second * seconds {
                calls += 1;
                if let Some(w) = sampler.weight(start + at, RATE, rng.next()) {
                    kept += 1;
                    weights += u64::from(w);
                }
                at += step;
            }
        }
        (calls, kept, weights)
    }

    // One run's total is off by sampling noise; summed over seeds the error
    // shows the bias, which must be none
    fn error_over_seeds(phases: &[(u64, u64)]) -> f64 {
        let (calls, weights) = (0..20).fold((0, 0), |(calls, weights), seed| {
            let (c, _, w) = run(phases, seed);
            (calls + c, weights + w)
        });
        weights.abs_diff(calls) as f64 / calls as f64
    }

    #[test]
    fn below_the_rate_every_call_is_kept() {
        let (calls, kept, weights) = run(&[(RATE / 2, 5)], 42);
        assert_eq!(kept, calls);
        assert_eq!(weights, calls);
    }

    #[test]
    fn above_the_rate_weights_add_up() {
        let (calls, kept, _) = run(&[(10 * RATE, 5)], 42);
        // About 1 in 11 kept once a full second has been counted
        assert!(kept < calls / 5, "kept {kept} of {calls}");
        let error = error_over_seeds(&[(10 * RATE, 5)]);
        assert!(error < 0.03, "error {error}");
    }

    #[test]
    fn a_burst_after_a_quiet_period_stays_unbiased() {
        let error = error_over_seeds(&[(RATE / 10, 3), (50 * RATE, 2)]);
        assert!(error < 0.03, "error {error}");
    }
}
