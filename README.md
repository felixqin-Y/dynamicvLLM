# vLLM Development Summary

## Motivation

The original congestion-control integration treated several vLLM scheduler-facing knobs as restart-bound. That made the controller operationally expensive: a good recommendation could still require tearing down the engine, losing GPU occupancy, and polluting any throughput comparison with control-plane downtime.

The goal of this work was to move the scheduler-facing portion of the control surface into a live runtime reconfiguration path so the server can stay up while the controller adjusts the active operating point. Prefix caching is now treated as always on.

## What Changed

### New live runtime config path

Added a runtime config utility path through the V1 engine:

- `vllm/vllm/engine/protocol.py`
- `vllm/vllm/v1/engine/async_llm.py`
- `vllm/vllm/v1/engine/core.py`
- `vllm/vllm/entrypoints/serve/runtime_config/api_router.py`
- `vllm/vllm/entrypoints/serve/__init__.py`

This exposes a dev-mode `POST /update_runtime_config` API that applies runtime updates without restarting the server.

### Knobs that are now live-mutable

The active runtime update payload now covers:

- `max_num_batched_tokens`
- `max_num_seqs`
- `max_model_len`
- `max_num_partial_prefills`
- `max_long_partial_prefills`
- `long_prefill_token_threshold`
- `enable_chunked_prefill`
- `scheduler_reserve_full_isl`
- `stream_interval`

These are treated as live runtime limits inside the controller/harness model as well.

### Boot-only knobs that remain outside the live path

These still define the boot envelope because they affect allocation shape, compiled kernels, or executor structure:

- `gpu_memory_utilization`
- `block_size`
- `kv_cache_dtype`
- `kv_offloading_size_gib`
- `async_scheduling`
- `speculative_config`

In the outer project this is reflected by splitting:

- `runtime_signature()`
- `boot_signature()`
- `restart_signature()`

in `src/vllm_congestion_control/models.py`.

### Worker-side support

The worker path now updates active limits in both runner implementations, not just one:

- `vllm/vllm/v1/worker/gpu_worker.py`
- `vllm/vllm/v1/worker/gpu_model_runner.py`
- `vllm/vllm/v1/worker/gpu/model_runner.py`
- `vllm/vllm/v1/core/sched/scheduler.py`
- `vllm/vllm/v1/engine/output_processor.py`

That was necessary because this local branch still exercises the V1 `GPUModelRunner` in the real server path.

### Harness integration

The outer harness now uses the live runtime API instead of treating these knobs as restart-bound:

- `src/vllm_congestion_control/server.py`
- `src/vllm_congestion_control/comparison.py`
- `src/vllm_congestion_control/policy.py`

The server wrapper launches the patched local vLLM source, forces prefix caching on, and posts runtime updates through `update_control(...)`.

## Major Development Issues

### 1. Boot envelope vs active runtime state had to be separated cleanly

The original config model mixed knobs that shape allocator/kernel state with knobs that only affect active scheduling limits. That was too coarse. The fix was to explicitly separate boot-only state from live-mutable state in both vLLM and the outer controller.

### 2. The real server path was still using the V1 runner

Initial worker support was added only to `vllm/vllm/v1/worker/gpu/model_runner.py`, but the local server branch was still instantiating `vllm.v1.worker.gpu_model_runner.GPUModelRunner`. Real source-tree tests caught this gap. The V1 runner now has matching runtime limit support.

### 3. Scheduler state writeback was incomplete

The first real GPU validation run exposed a correctness bug: `scheduler_reserve_full_isl` was accepted and applied internally, but the returned active config stayed stale because `Scheduler.update_runtime_limits(...)` updated an internal field without writing back to `scheduler_config`. That is now fixed in `vllm/vllm/v1/core/sched/scheduler.py`, and covered by a direct test.

### 4. Local source overlay and installed binary artifacts were mismatched

Running the patched source directly surfaced several environment issues:

- `python -m vllm` was not a valid entrypoint for this tree, so the wrapper had to launch `python -m vllm.entrypoints.cli.main serve`
- local source needed staged compiled artifacts from the installed package
- the local overlay also needed the `vllm_flash_attn` Python tree mirrored, not just `.so` files
- the compile backend still hits a local op mismatch on this machine:
  `torch.ops._C.silu_and_mul_per_block_quant`

Because of that last issue, the direct live runtime validation was run with `--enforce-eager`. That does not change the runtime config semantics being validated, but it does mean the functional validation artifact is eager-mode.

### 5. Startup and runtime do not have identical invariants on this branch

This local branch rejects some concurrent partial-prefill settings at startup even though the runtime update path can safely move within the boot envelope later. That forced the harness to distinguish between:

- a larger boot-time envelope
- a more conservative startup point
- later live updates into the envelope

### 6. Live shrinking needs active-load guards

Shrinking `max_num_seqs` or `max_model_len` under load is only safe if the new limit still covers:

- the current number of running requests
- the active request context footprint

Those guards were added in `vllm/vllm/v1/engine/core.py`.

## Validation

### Project-side tests

Passed:

- `pytest tests/test_policy.py tests/test_comparison.py tests/test_server.py`

Result: `18 passed`

### vLLM source-tree targeted tests

Passed:

- `pytest tests/v1/engine/test_runtime_config.py tests/v1/worker/test_gpu_model_runner.py::test_update_runtime_limits_updates_active_model_runner_limits tests/v1/worker/test_gpu_model_runner.py::test_update_runtime_limits_rejects_capacity_violation tests/entrypoints/serve/test_runtime_config.py`

Result: `10 passed`

These tests cover:

- engine-core runtime config validation and state propagation
- scheduler writeback for `scheduler_reserve_full_isl`
- frontend `AsyncLLM` state sync
- V1 worker runner active limit updates
- serve API request/response behavior

### Real GPU validation

Artifact:

- `artifacts/live-runtime-validation-20260414e/live_runtime_validation.json`
- `artifacts/live-runtime-validation-20260414e/live_runtime_validation.md`

Environment:

- model: `Qwen/Qwen3.5-4B`
- hardware: current laptop `5090`
- server path: patched local vLLM source
- validation mode: eager, due the local compile-backend/source-overlay mismatch described above

Observed behavior:

- server booted once and stayed up
- runtime updates were accepted while requests were active
- updates were applied under `4` and `6` concurrently running requests
- no request timeouts
- no server errors
- no OOMs

Key live updates confirmed on the final run:

- shrink under load to `max_num_seqs=4`, `max_num_batched_tokens=4096`, `max_model_len=8192`, `scheduler_reserve_full_isl=False`, `stream_interval=2`
- grow under load to `max_num_seqs=6`, `max_num_batched_tokens=6144`, `max_model_len=16384`, `max_num_partial_prefills=2`
- grow back to the full envelope at `max_num_seqs=8`, `max_num_batched_tokens=8192`, `max_model_len=32768`

## Remaining Caveat

The live runtime reconfiguration path is now working for scheduler-facing engine knobs, but the local source overlay still has a compile-backend mismatch on this machine outside eager mode. That is separate from the runtime mutability work. If this needs to be productionized in compiled mode, the next task is to reconcile the patched local source with the installed custom op set rather than widening the runtime control surface further.

