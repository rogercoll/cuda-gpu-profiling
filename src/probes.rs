//! The otel_gpu_v1:event USDT probe the profiler attaches to.

use std::sync::atomic::{AtomicU16, Ordering};

use crate::event::Event;

// Raised by the kernel while a profiler is attached to the probe (a USDT
// semaphore). It must live in the file, in a writable section, for the kernel
// to find it by file offset.
#[link_section = ".probes"]
static SEMAPHORE: AtomicU16 = AtomicU16::new(0);

/// Whether a profiler is attached to the probe
pub fn attached() -> bool {
    SEMAPHORE.load(Ordering::Relaxed) > 0
}

// The contract pins the event pointer to rax (x86_64) or x0 (aarch64), so the
// profiler never has to decode where a compiler put it; it refuses any other
// register. Hence asm instead of the `probe` crate, which lets the compiler
// pick it.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("USDT probes are only implemented for x86_64 and aarch64");

// Emits a SystemTap SDT probe like <sys/sdt.h>: a `nop` at the probe site and
// a .note.stapsdt entry with its address, provider, name and argument spec.
// The trailing tokens are the asm! operands and options.
macro_rules! sdt {
    ($name:literal, $args:literal, $($operands:tt)*) => {
        unsafe {
            core::arch::asm!(
                "990: nop",
                ".pushsection .note.stapsdt,\"?\",\"note\"",
                ".balign 4",
                ".4byte 992f-991f, 994f-993f, 3",
                "991: .asciz \"stapsdt\"",
                "992: .balign 4",
                "993: .8byte 990b",                // probe address
                ".8byte _.stapsdt.base",           // for prelink adjustment
                ".8byte {sem}",                    // semaphore address
                ".asciz \"otel_gpu_v1\"",          // provider
                concat!(".asciz \"", $name, "\""),
                concat!(".asciz \"", $args, "\""),
                "994: .balign 4",
                ".popsection",
                ".ifndef _.stapsdt.base",
                ".pushsection .stapsdt.base,\"aGR\",\"progbits\",.stapsdt.base,comdat",
                ".weak _.stapsdt.base",
                ".hidden _.stapsdt.base",
                "_.stapsdt.base: .space 1",
                ".size _.stapsdt.base, 1",
                ".popsection",
                ".endif",
                sem = sym SEMAPHORE,
                $($operands)*
            )
        }
    };
}

// The only site firing the probe: the profiler refuses a library with more,
// so the compiler must not inline or copy it.
#[inline(never)]
pub fn event(event: &Event) {
    #[cfg(target_arch = "x86_64")]
    sdt!("event", "8@%rax",
        in("rax") event as *const Event,
        options(att_syntax, readonly, nostack, preserves_flags));
    #[cfg(target_arch = "aarch64")]
    sdt!("event", "8@x0",
        in("x0") event as *const Event,
        options(readonly, nostack, preserves_flags));
}
