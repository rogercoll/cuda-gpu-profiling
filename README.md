# cudaprofiling

CUDA injection agent: loaded by the CUDA driver through
`CUDA_INJECTION64_PATH`, it uses CUPTI to observe kernel launches and
GPU execution, and reports them to the OTel eBPF profiler as a producer of the
`otel_gpu_v1` contract
([RFC](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)).

## How it works

1. **Injection.** The CUDA driver loads `libcudaprofiling.so` when
   `CUDA_INJECTION64_PATH` points to it and calls `InitializeInjection`.
   CUPTI (`libcupti.so.13` or `.12`, the one the app already loaded first) is
   loaded with `dlopen`, not linked.
2. **Launches (CPU side).** A CUPTI callback on the driver's launch calls
   (`cuLaunchKernel`, `cuLaunchKernelEx`, cooperative and graph launches) and
   memory copies and fills fires the USDT probe `otel_gpu_v1:event` with a
   `LAUNCH` event on the app thread, where the profiler captures the CPU stack.
3. **Work (GPU side).** CUPTI activity records give each kernel's, copy's and
   fill's start and end on the GPU. Records are flushed when the app
   synchronizes (`cuCtx/Stream/EventSynchronize`) and at exit, and each one
   fires a `KERNEL`, copy or `FILL` event whose protobuf payload holds the
   kernel name, duration, bytes, and the UUID and name of the GPU.
4. **Join.** The profiler (`probes/gpu` in the ebpf-profiler fork) matches
   both events by `(pid, correlation_id)` and reports `gpu_kernel_time`,
   `gpu_mem_time` and `gpu_mem_bytes`: the launch stack with the kernel or the
   copy direction as leaf frame, and the GPU as `hw.*` attributes.

The probe passes one pointer to the event, pinned to rax (x0 on arm64) as the
contract requires, from a single site.

The agent only works while a profiler is attached: the kernel raises the
probe's USDT semaphore while a uprobe is on it. Every CUDA call the agent
handles compares it with the tracing state and, when they differ, wakes a
background thread that turns CUPTI's activity recording on or off, off the
app's threads as that can take seconds. Nothing polls: without a profiler,
each call costs one read of the semaphore.

While a profiler is attached, the agent reports a few calls per second of each
kind and drops the rest: their launches send no stack and their work is not
reported. Each reported call carries a sample weight, the number of calls it
stands for, so the profiler's totals stay right on average. Kernel launches are
sampled per kernel name, so a kernel launched less often than the rate is
always reported and rare, expensive kernels are not sampled away.

| Variable | Default | |
|---|---|---|
| `CUDAPROFILING_SAMPLE_RATE` | 20 | Reported calls per second per kernel, and memory calls per second. 0 reports every call. |
| `CUDAPROFILING_GRAPH_SAMPLE_RATE` | 20 (0 if the above is 0) | Reported CUDA graph launches per second. |

Built with the `otlp` feature (`cargo build --release --features otlp`) and
run with `CUDAPROFILING_METRICS=otlp`, the agent also exports the process's
exact GPU usage as OTLP metrics over HTTP, counted from every record whether
sampling reports it or not, each by the GPU's `hw.id` and `hw.name`:

| Metric | Unit | |
|---|---|---|
| `gpu.kernel.time` | `s` | Time the GPU spent running the process's kernels |
| `gpu.kernel.executions` | `{execution}` | Kernels the GPU ran for the process |
| `gpu.memory.copy.time` | `s` | Time spent copying memory, by `cuda.memcpy.kind` (`HtoD`, `DtoH`, `DtoD`, `HtoH`) |
| `gpu.memory.copies` | `{copy}` | Memory copies, by `cuda.memcpy.kind` |
| `gpu.memory.copy.io` | `By` | Bytes copied, by `cuda.memcpy.kind` |
| `gpu.memory.fill.time` | `s` | Time spent filling memory (memset) |
| `gpu.memory.fills` | `{fill}` | Memory fills |
| `gpu.memory.fill.io` | `By` | Bytes filled |
 The
OpenTelemetry SDK reads the standard variables: `OTEL_EXPORTER_OTLP_ENDPOINT`
(default `http://localhost:4318`), `OTEL_SERVICE_NAME`,
`OTEL_RESOURCE_ATTRIBUTES` and `OTEL_METRIC_EXPORT_INTERVAL` (default 60 s).
The counters only grow while a profiler is attached, since CUPTI records
nothing otherwise, and the last export at exit delays the exit by up to 5 s
(the SDK's shutdown timeout) if the endpoint does not answer.

CUPTI takes one subscriber per process, and the agent subscribes when it is
loaded, even without a profiler attached. Other CUPTI tools in the same process
then get no GPU data: `torch.profiler` logs
`CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED` and records no kernels, and
Nsight Systems and DCGM profiling are expected to fail the same way.

## TODO

More information for engineers, in order:

- [ ] Launch-to-start time: send the kernel's `start_ns` (CLOCK_BOOTTIME, as
      agreed on the RFC) so the profiler can tell per stack whether work queues
      behind other kernels (GPU-bound) or the GPU waits for the host (CPU-bound)
- [ ] NVTX ranges: be the NVTX injection library too and send the active
      ranges (`aten::conv2d`, `train_step`) with each call's work, which names
      GPU work on threads without Python frames (autograd, CUDA graphs)
- [ ] Kernel launch shape: grid and block size, registers and shared memory,
      to find kernels too small to fill the GPU
- [ ] Stream and graph IDs, to see overlapping streams and which CUDA graph node
      a kernel is
- [ ] Exact kernel counts and GPU time per kernel as OTel metrics, unaffected by
      sampling
- [ ] Allocations and frees per stack (for PyTorch, maybe through its own
      `pytorch:malloc`/`pytorch:free` USDT probes in the profiler instead)
- [ ] PC sampling: stall reasons and cubin export (heavy, opt-in)

Robustness and cost:

- [ ] Flush on implicit syncs (blocking memcpy)
- [ ] Error probe, so the profiler sees agent failures
- [ ] Subscribe to CUPTI only while a profiler is attached, so other CUPTI tools
      such as `torch.profiler` work the rest of the time
- [ ] Tests with mock CUPTI (no GPU needed)
