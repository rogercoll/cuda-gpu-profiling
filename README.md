# cudaprofiling

CUDA injection agent: loaded by the CUDA driver through
`CUDA_INJECTION64_PATH`, it uses CUPTI to observe kernel launches and
GPU execution, and exposes them as USDT probes.

## How it works

1. **Injection.** The CUDA driver loads `libcudaprofiling.so` when
   `CUDA_INJECTION64_PATH` points to it and calls `InitializeInjection`.
   CUPTI (`libcupti.so.13`) is loaded with `dlopen`, not linked.
2. **Launches (CPU side).** A CUPTI callback on `cuLaunchKernel` fires the
   USDT probe `gpuprofiling:launch(correlation_id)` on the app thread, where
   the profiler captures the CPU stack.
3. **Kernels (GPU side).** CUPTI activity records give each kernel's start
   and end on the GPU. Records are flushed when the app synchronizes
   (`cuCtx/Stream/EventSynchronize`) and at exit, and each one fires
   `gpuprofiling:kernel(correlation_id, start, end, device, stream, name)`.
   Times are `CLOCK_MONOTONIC`, the clock eBPF uses.
4. **Join.** The profiler (`probes/cuda` in the ebpf-profiler fork) matches
   both probes by `(pid, correlation_id)` and reports a `gpu_time` sample:
   the launch stack with the kernel as leaf frame, weighted by `end - start`.

Probe arguments are pinned to the calling-convention registers, so eBPF can
read them from fixed registers (no attach cookie, which needs Linux 5.15).

## TODO

- [ ] Rate-limit launches for high launch rates (e.g. PyTorch), and only emit
      kernel records of sampled launches
- [ ] Enable on attach: USDT semaphores, idle CUPTI when nobody listens
- [ ] More launch APIs: `cuLaunchKernelEx`, `_ptsz`, cooperative, CUDA graphs
- [ ] Flush on implicit syncs (blocking memcpy)
- [ ] Intern kernel names instead of a pointer per event
- [ ] Batch kernel records into one probe call
- [ ] Error probe, so the profiler sees agent failures
- [ ] CUDA 12 (`libcupti.so.12`)
- [ ] Profiler: bound unmatched correlator entries, fix the exit race
- [ ] Profiler: device and stream as sample attributes
- [ ] PyTorch test app
- [ ] Tests with mock CUPTI (no GPU needed)
- [ ] PC sampling: stall reasons and cubin export (phase 2)
