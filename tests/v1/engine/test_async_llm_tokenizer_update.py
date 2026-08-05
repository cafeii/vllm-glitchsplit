# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCoreProc


def test_keep_pause_acknowledges_frozen_requests_without_waiting_for_idle():
    engine_core = EngineCoreProc.__new__(EngineCoreProc)
    engine_core.scheduler = MagicMock()
    engine_core.has_work = MagicMock(return_value=True)
    engine_core._idle_state_callbacks = []

    result = EngineCoreProc.pause_scheduler(
        engine_core, mode="keep", clear_cache=False
    )

    assert result is None
    engine_core.scheduler.set_pause_state.assert_called_once_with(
        PauseState.PAUSED_ALL
    )
    assert engine_core._idle_state_callbacks == []


def test_tokenizer_update_freeze_restores_prior_pause_state():
    engine_core = EngineCoreProc.__new__(EngineCoreProc)
    engine_core.scheduler = MagicMock()
    engine_core.scheduler.pause_state = PauseState.PAUSED_NEW

    previous_state = engine_core.freeze_scheduler_for_tokenizer_update()

    assert previous_state == int(PauseState.PAUSED_NEW)
    engine_core.scheduler.set_pause_state.assert_called_once_with(
        PauseState.PAUSED_ALL
    )

    engine_core.scheduler.set_pause_state.reset_mock()
    engine_core.restore_scheduler_after_tokenizer_update(previous_state)
    engine_core.scheduler.set_pause_state.assert_called_once_with(
        PauseState.PAUSED_NEW
    )


@pytest.mark.asyncio
async def test_update_tokenizer_refreshes_frontend_and_engine(
    monkeypatch: pytest.MonkeyPatch,
):
    engine = AsyncLLM.__new__(AsyncLLM)
    engine.model_config = SimpleNamespace(tokenizer="old-tokenizer")
    engine.vllm_config = SimpleNamespace(reasoning_config=MagicMock())
    engine.renderer = MagicMock()
    engine.output_processor = MagicMock()
    engine.engine_core = MagicMock()
    engine.engine_core.update_tokenizer_async = AsyncMock()
    engine.engine_core.freeze_scheduler_for_tokenizer_update_async = AsyncMock(
        return_value=int(PauseState.UNPAUSED)
    )
    engine.engine_core.restore_scheduler_after_tokenizer_update_async = AsyncMock()
    engine._tokenizer_update_lock = asyncio.Lock()

    tokenizer = MagicMock()
    clear_tokenizer_caches = MagicMock()
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.clear_tokenizer_caches",
        clear_tokenizer_caches,
    )
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.get_tokenizer_from_model_config",
        lambda model_config, tokenizer_path: tokenizer,
    )

    result = await AsyncLLM.update_tokenizer(engine, "new-tokenizer")

    assert result is tokenizer
    clear_tokenizer_caches.assert_called_once_with()
    freeze = engine.engine_core.freeze_scheduler_for_tokenizer_update_async
    restore = engine.engine_core.restore_scheduler_after_tokenizer_update_async
    freeze.assert_awaited_once_with()
    restore.assert_awaited_once_with(int(PauseState.UNPAUSED))
    engine.engine_core.update_tokenizer_async.assert_awaited_once_with(
        "new-tokenizer"
    )
    assert engine.model_config.tokenizer == "new-tokenizer"
    engine.vllm_config.reasoning_config.refresh_token_ids.assert_called_once_with(
        engine.model_config
    )
    engine.renderer.update_tokenizer.assert_called_once_with(tokenizer)
    engine.output_processor.update_tokenizer.assert_called_once_with(tokenizer)


@pytest.mark.asyncio
async def test_update_tokenizer_preserves_existing_pause_state(
    monkeypatch: pytest.MonkeyPatch,
):
    engine = AsyncLLM.__new__(AsyncLLM)
    engine.model_config = SimpleNamespace(tokenizer="old-tokenizer")
    engine.vllm_config = SimpleNamespace(reasoning_config=None)
    engine.renderer = MagicMock()
    engine.output_processor = MagicMock()
    engine.engine_core = MagicMock()
    engine.engine_core.update_tokenizer_async = AsyncMock()
    engine.engine_core.freeze_scheduler_for_tokenizer_update_async = AsyncMock(
        return_value=int(PauseState.PAUSED_ALL)
    )
    engine.engine_core.restore_scheduler_after_tokenizer_update_async = AsyncMock()
    engine._tokenizer_update_lock = asyncio.Lock()

    tokenizer = MagicMock()
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.clear_tokenizer_caches",
        MagicMock(),
    )
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.get_tokenizer_from_model_config",
        lambda model_config, tokenizer_path: tokenizer,
    )

    await AsyncLLM.update_tokenizer(engine, "new-tokenizer")

    freeze = engine.engine_core.freeze_scheduler_for_tokenizer_update_async
    restore = engine.engine_core.restore_scheduler_after_tokenizer_update_async
    freeze.assert_awaited_once_with()
    restore.assert_awaited_once_with(int(PauseState.PAUSED_ALL))
