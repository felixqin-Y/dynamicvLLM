# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCore


def _make_engine_core() -> tuple[EngineCore, SimpleNamespace, SimpleNamespace]:
    scheduler_config = SimpleNamespace(
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        max_num_partial_prefills=1,
        max_long_partial_prefills=1,
        long_prefill_token_threshold=4096,
        enable_chunked_prefill=True,
        scheduler_reserve_full_isl=True,
        stream_interval=1,
    )
    model_config = SimpleNamespace(max_model_len=32768)
    scheduler = SimpleNamespace(
        max_num_batched_tokens_capacity=8192,
        max_num_scheduled_tokens_capacity=8192,
        max_num_running_reqs_capacity=8,
        max_model_len_capacity=32768,
        running={"req-0": object(), "req-1": object()},
        requests={
            "req-0": SimpleNamespace(num_tokens=1024),
            "req-1": SimpleNamespace(num_tokens=2048),
        },
    )
    def _apply_scheduler_update(**updates):
        scheduler_config.max_num_batched_tokens = updates["max_num_batched_tokens"]
        scheduler_config.max_num_seqs = updates["max_num_seqs"]
        scheduler_config.max_num_partial_prefills = updates["max_num_partial_prefills"]
        scheduler_config.max_long_partial_prefills = updates["max_long_partial_prefills"]
        scheduler_config.long_prefill_token_threshold = updates[
            "long_prefill_token_threshold"
        ]
        scheduler_config.enable_chunked_prefill = updates["enable_chunked_prefill"]
        scheduler_config.scheduler_reserve_full_isl = updates[
            "scheduler_reserve_full_isl"
        ]
        model_config.max_model_len = updates["max_model_len"]
    scheduler.update_runtime_limits = MagicMock(side_effect=_apply_scheduler_update)

    engine = object.__new__(EngineCore)
    engine.vllm_config = SimpleNamespace(
        scheduler_config=scheduler_config,
        model_config=model_config,
    )
    engine.scheduler = scheduler
    engine.collective_rpc = MagicMock()
    return engine, scheduler_config, scheduler


def test_engine_core_update_runtime_config_applies_live_limits():
    engine, scheduler_config, scheduler = _make_engine_core()

    result = EngineCore.update_runtime_config(
        engine,
        {
            "max_num_batched_tokens": 4096,
            "max_num_seqs": 4,
            "max_model_len": 8192,
            "max_num_partial_prefills": 2,
            "max_long_partial_prefills": 2,
            "long_prefill_token_threshold": 2048,
            "enable_chunked_prefill": True,
            "scheduler_reserve_full_isl": False,
            "stream_interval": 2,
        },
    )

    engine.collective_rpc.assert_called_once_with(
        "update_runtime_limits",
        kwargs={
            "max_num_batched_tokens": 4096,
            "max_num_seqs": 4,
            "max_model_len": 8192,
        },
    )
    scheduler.update_runtime_limits.assert_called_once_with(
        max_num_batched_tokens=4096,
        max_num_seqs=4,
        max_model_len=8192,
        max_num_partial_prefills=2,
        max_long_partial_prefills=2,
        long_prefill_token_threshold=2048,
        enable_chunked_prefill=True,
        scheduler_reserve_full_isl=False,
    )
    assert scheduler_config.stream_interval == 2
    assert result["active"] == {
        "max_num_batched_tokens": 4096,
        "max_num_seqs": 4,
        "max_model_len": 8192,
        "max_num_partial_prefills": 2,
        "max_long_partial_prefills": 2,
        "long_prefill_token_threshold": 2048,
        "enable_chunked_prefill": True,
        "scheduler_reserve_full_isl": False,
        "stream_interval": 2,
    }
    assert result["capacities"] == {
        "max_num_batched_tokens": 8192,
        "max_num_seqs": 8,
        "max_model_len": 32768,
    }


def test_engine_core_update_runtime_config_rejects_shrinking_below_active_context():
    engine, _, _ = _make_engine_core()

    with pytest.raises(
        ValueError,
        match="active request context footprint",
    ):
        EngineCore.update_runtime_config(
            engine,
            {
                "max_model_len": 1024,
                "long_prefill_token_threshold": 1024,
            },
        )


def test_engine_core_update_runtime_config_rejects_envelope_violation():
    engine, _, _ = _make_engine_core()

    with pytest.raises(ValueError, match="max_num_seqs exceeds boot-time envelope"):
        EngineCore.update_runtime_config(engine, {"max_num_seqs": 16})


def test_scheduler_update_runtime_limits_persists_scheduler_reserve_full_isl():
    scheduler = object.__new__(Scheduler)
    scheduler.max_num_batched_tokens_capacity = 8192
    scheduler.max_num_scheduled_tokens_capacity = 8192
    scheduler.max_num_running_reqs_capacity = 8
    scheduler.max_model_len_capacity = 32768
    scheduler.max_num_running_reqs = 8
    scheduler.max_num_scheduled_tokens = 8192
    scheduler.max_model_len = 32768
    scheduler.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        max_num_partial_prefills=1,
        max_long_partial_prefills=1,
        long_prefill_token_threshold=6656,
        enable_chunked_prefill=True,
        scheduler_reserve_full_isl=True,
    )
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32768))
    scheduler.kv_cache_manager = SimpleNamespace(
        max_model_len=32768,
        coordinator=SimpleNamespace(max_model_len=32768),
    )

    Scheduler.update_runtime_limits(
        scheduler,
        max_num_batched_tokens=4096,
        max_num_seqs=4,
        max_model_len=8192,
        max_num_partial_prefills=1,
        max_long_partial_prefills=1,
        long_prefill_token_threshold=2048,
        enable_chunked_prefill=True,
        scheduler_reserve_full_isl=False,
    )

    assert scheduler.scheduler_config.scheduler_reserve_full_isl is False
    assert scheduler.scheduler_reserve_full_isl is False


def test_scheduler_update_runtime_limits_recomputes_speculative_scheduled_capacity():
    scheduler = object.__new__(Scheduler)
    scheduler.max_num_batched_tokens_capacity = 8704
    scheduler.max_num_scheduled_tokens_capacity = 8404
    scheduler.max_num_running_reqs_capacity = 20
    scheduler.max_model_len_capacity = 32768
    scheduler.max_num_running_reqs = 20
    scheduler.max_num_scheduled_tokens = 8404
    scheduler.max_model_len = 32768
    scheduler.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=8704,
        max_num_seqs=20,
        max_num_scheduled_tokens=8404,
        max_num_partial_prefills=1,
        max_long_partial_prefills=1,
        long_prefill_token_threshold=8192,
        enable_chunked_prefill=True,
        scheduler_reserve_full_isl=True,
    )
    scheduler.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32768),
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=15),
    )
    scheduler.kv_cache_manager = SimpleNamespace(
        max_model_len=32768,
        coordinator=SimpleNamespace(max_model_len=32768),
    )

    Scheduler.update_runtime_limits(
        scheduler,
        max_num_batched_tokens=8704,
        max_num_seqs=20,
        max_model_len=32768,
        max_num_partial_prefills=1,
        max_long_partial_prefills=1,
        long_prefill_token_threshold=8192,
        enable_chunked_prefill=True,
        scheduler_reserve_full_isl=True,
    )

    assert scheduler.max_num_scheduled_tokens_capacity == 8404
    assert scheduler.max_num_scheduled_tokens == 8404

    Scheduler.update_runtime_limits(
        scheduler,
        max_num_batched_tokens=8704,
        max_num_seqs=8,
        max_model_len=32768,
        max_num_partial_prefills=1,
        max_long_partial_prefills=1,
        long_prefill_token_threshold=8192,
        enable_chunked_prefill=True,
        scheduler_reserve_full_isl=True,
    )

    assert scheduler.max_num_scheduled_tokens_capacity == 8584
    assert scheduler.max_num_scheduled_tokens == 8584


def test_engine_core_update_runtime_config_uses_raw_batch_envelope_under_speculation():
    engine, _, scheduler = _make_engine_core()
    scheduler.max_num_batched_tokens_capacity = 8704
    scheduler.max_num_scheduled_tokens_capacity = 8404
    scheduler.max_num_running_reqs_capacity = 20
    scheduler.update_runtime_limits = MagicMock()

    result = EngineCore.update_runtime_config(
        engine,
        {
            "max_num_batched_tokens": 8704,
            "max_num_seqs": 20,
        },
    )

    scheduler.update_runtime_limits.assert_called_once()
    assert result["capacities"]["max_num_batched_tokens"] == 8704


def test_async_llm_update_runtime_config_updates_frontend_state():
    active = {
        "max_num_batched_tokens": 6144,
        "max_num_seqs": 6,
        "max_model_len": 16384,
        "max_num_partial_prefills": 2,
        "max_long_partial_prefills": 2,
        "long_prefill_token_threshold": 4096,
        "enable_chunked_prefill": True,
        "scheduler_reserve_full_isl": False,
        "stream_interval": 3,
    }

    engine = object.__new__(AsyncLLM)
    engine.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=4096,
            max_num_seqs=4,
            max_num_partial_prefills=1,
            max_long_partial_prefills=1,
            long_prefill_token_threshold=2048,
            enable_chunked_prefill=True,
            scheduler_reserve_full_isl=True,
            stream_interval=1,
        ),
        model_config=SimpleNamespace(max_model_len=8192),
    )
    engine.output_processor = MagicMock()
    engine.engine_core = SimpleNamespace(
        call_utility_async=AsyncMock(
            return_value={
                "active": active,
                "capacities": {
                    "max_num_batched_tokens": 8192,
                    "max_num_seqs": 8,
                    "max_model_len": 32768,
                },
            }
        ),
        shutdown=MagicMock(),
    )

    result = asyncio.run(
        AsyncLLM.update_runtime_config(
            engine,
            {"max_num_seqs": 6, "stream_interval": 3},
        )
    )

    engine.engine_core.call_utility_async.assert_awaited_once_with(
        "update_runtime_config",
        {"max_num_seqs": 6, "stream_interval": 3},
    )
    scheduler_config = engine.vllm_config.scheduler_config
    assert scheduler_config.max_num_batched_tokens == 6144
    assert scheduler_config.max_num_seqs == 6
    assert scheduler_config.max_num_partial_prefills == 2
    assert scheduler_config.max_long_partial_prefills == 2
    assert scheduler_config.long_prefill_token_threshold == 4096
    assert scheduler_config.enable_chunked_prefill is True
    assert scheduler_config.scheduler_reserve_full_isl is False
    assert scheduler_config.stream_interval == 3
    assert engine.vllm_config.model_config.max_model_len == 16384
    engine.output_processor.update_stream_interval.assert_called_once_with(3)
    assert result["active"] == active
