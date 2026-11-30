# cudaprofiling

CUDA injection agent: loaded by the CUDA driver through
`CUDA_INJECTION64_PATH`, it uses CUPTI to observe kernel launches and
GPU execution, and reports them to the OTel eBPF profiler as a producer of the
`otel_gpu_v1` contract
([RFC](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)).

## How it works

1. **Injection.** The CUDA driver loads `libcudaprofiling.so` when
   `CUDA_INJECTION64_PATH` points to it and calls `InitializeInjection`.
   CUPTI (`libcupti.so.13`) is loaded with `dlopen`, not linked.
2. **Launches (CPU side).** A CUPTI callback on the driver's launch calls
   (`cuLaunchKernel`, `cuLaunchKernelEx`, cooperative and graph launches, found
   by name so new variants are tracked too) fires the USDT probe
   `otel_gpu_v1:event` with a `LAUNCH` event on the app thread, where the
   profiler captures the CPU stack.
3. **Kernels (GPU side).** CUPTI activity records give each kernel's start
   and end on the GPU. Records are flushed when the app synchronizes
   (`cuCtx/Stream/EventSynchronize`) and at exit, and each one fires a
   `KERNEL` event whose protobuf payload holds the kernel name, duration and
   GPU index.
4. **Join.** The profiler (`probes/gpu` in the ebpf-profiler fork) matches
   both events by `(pid, correlation_id)` and reports `gpu_kernel_time`: the
   launch stack with the kernel as leaf frame.

The probe passes one pointer to the event, pinned to rax (x0 on arm64) as the
contract requires, from a single site.

## TODO

- [ ] Rate-limit launches for high launch rates (e.g. PyTorch), and only emit
      kernel records of sampled launches
- [ ] Enable on attach: USDT semaphores, idle CUPTI when nobody listens
- [ ] Flush on implicit syncs (blocking memcpy)
- [ ] Error probe, so the profiler sees agent failures
- [ ] CUDA 12 (`libcupti.so.12`)
- [ ] Tests with mock CUPTI (no GPU needed)
- [ ] PC sampling: stall reasons and cubin export (phase 2)
