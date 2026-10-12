//! USDT probes the profiler attaches to.

use std::ffi::c_char;

// Why not the `probe` crate: it lets the compiler pick each argument's
// register (`in(reg)`) and records the choice in the note. The profiler reads
// USDT arguments from fixed calling-convention registers instead (as the
// memory-profiling USDT support does), because reading per-site register specs
// needs bpf_get_attach_cookie (Linux 5.15) and the profiler supports 5.10.
// So arguments are pinned to rdi, rsi, rdx, rcx, r8, r9 (x86_64) or x0..x5
// (aarch64), and the note still describes them for other tools (bpftrace).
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
                ".8byte 0",                        // no semaphore
                ".asciz \"gpuprofiling\"",         // provider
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
                $($operands)*
            )
        }
    };
}

// Fired on the app thread at each kernel launch: eBPF captures the CPU
// stack here and keys it by correlation_id
pub fn launch(correlation_id: u32) {
    #[cfg(target_arch = "x86_64")]
    sdt!("launch", "8@%rdi",
        in("rdi") correlation_id as u64,
        options(att_syntax, readonly, nostack, preserves_flags));
    #[cfg(target_arch = "aarch64")]
    sdt!("launch", "8@x0",
        in("x0") correlation_id as u64,
        options(readonly, nostack, preserves_flags));
}

// Fired once per kernel record CUPTI delivers. Joins its launch through
// correlation_id; times are CLOCK_MONOTONIC ns
pub fn kernel(
    correlation_id: u32,
    start: u64,
    end: u64,
    device_id: u32,
    stream_id: u32,
    name: *const c_char,
) {
    #[cfg(target_arch = "x86_64")]
    sdt!("kernel", "8@%rdi 8@%rsi 8@%rdx 8@%rcx 8@%r8 8@%r9",
        in("rdi") correlation_id as u64, in("rsi") start, in("rdx") end,
        in("rcx") device_id as u64, in("r8") stream_id as u64, in("r9") name as u64,
        options(att_syntax, readonly, nostack, preserves_flags));
    #[cfg(target_arch = "aarch64")]
    sdt!("kernel", "8@x0 8@x1 8@x2 8@x3 8@x4 8@x5",
        in("x0") correlation_id as u64, in("x1") start, in("x2") end,
        in("x3") device_id as u64, in("x4") stream_id as u64, in("x5") name as u64,
        options(readonly, nostack, preserves_flags));
}
