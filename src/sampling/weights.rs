//! The weight of each kept call, by correlation ID, from its launch until its
//! work is reported. Lock-free: written on the app's threads, read on
//! CUPTI's. One table per process, as there is one agent.

use std::sync::atomic::{AtomicU64, Ordering};

// Correlation IDs are sequential, so a slot is reused after this many CUDA
// calls: ~5 s at 50,000 calls per second, longer than work takes to be
// reported. A reused slot loses the earlier call's work, never misattributes
// it. 2 MiB, in .bss: pages are only backed once touched.
const SLOTS: usize = 1 << 18;

// Each slot holds a correlation ID in the high half and its weight in the low
// half; 0 is empty, as weights start at 1
static SLOT: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];

/// Remembers that the call was kept with this weight
pub(super) fn keep(correlation_id: u32, weight: u32) {
    slot(correlation_id).store(
        u64::from(correlation_id) << 32 | u64::from(weight),
        Ordering::Relaxed,
    );
}

/// The weight of a kept call, None if it was not kept or its slot was reused
/// since. Not removed when read: the kernels of a CUDA graph share its ID.
pub(super) fn weight(correlation_id: u32) -> Option<u32> {
    let entry = slot(correlation_id).load(Ordering::Relaxed);
    ((entry >> 32) as u32 == correlation_id && entry as u32 > 0).then_some(entry as u32)
}

fn slot(correlation_id: u32) -> &'static AtomicU64 {
    &SLOT[correlation_id as usize % SLOTS]
}

#[cfg(test)]
mod tests {
    use super::*;

    // The table is shared: each test uses its own IDs

    #[test]
    fn a_kept_call_keeps_its_weight() {
        keep(10, 7);
        assert_eq!(weight(10), Some(7));
        // Read again, as each kernel of a CUDA graph does
        assert_eq!(weight(10), Some(7));
    }

    #[test]
    fn a_call_never_kept_has_no_weight() {
        assert_eq!(weight(20), None);
    }

    #[test]
    fn a_reused_slot_forgets_the_earlier_call() {
        keep(30, 3);
        keep(30 + SLOTS as u32, 5);
        assert_eq!(weight(30), None);
        assert_eq!(weight(30 + SLOTS as u32), Some(5));
    }
}
