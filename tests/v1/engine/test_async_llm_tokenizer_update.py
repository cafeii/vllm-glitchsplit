# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm.v1.engine.async_llm import AsyncLLM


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
    engine._tokenizer_update_lock = asyncio.Lock()
    engine.is_paused = AsyncMock(return_value=False)
    engine.pause_generation = AsyncMock()
    engine.resume_generation = AsyncMock()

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
    engine.pause_generation.assert_awaited_once_with(
        mode="wait", clear_cache=False
    )
    engine.engine_core.update_tokenizer_async.assert_awaited_once_with(
        "new-tokenizer"
    )
    assert engine.model_config.tokenizer == "new-tokenizer"
    engine.vllm_config.reasoning_config.refresh_token_ids.assert_called_once_with(
        engine.model_config
    )
    engine.renderer.update_tokenizer.assert_called_once_with(tokenizer)
    engine.output_processor.update_tokenizer.assert_called_once_with(tokenizer)
    engine.resume_generation.assert_awaited_once_with()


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
    engine._tokenizer_update_lock = asyncio.Lock()
    engine.is_paused = AsyncMock(return_value=True)
    engine.pause_generation = AsyncMock()
    engine.resume_generation = AsyncMock()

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

    engine.pause_generation.assert_not_awaited()
    engine.resume_generation.assert_not_awaited()
