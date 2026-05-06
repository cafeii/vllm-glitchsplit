# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable

import torch.nn as nn

from vllm.tokenizers import TokenizerLike

_TOKENIZER_ATTRS = ("tokenizer", "_tokenizer")


def _is_tokenizer_like(obj: object) -> bool:
    return all(
        hasattr(obj, attr)
        for attr in ("encode", "decode", "convert_ids_to_tokens")
    )


def replace_tokenizer_attributes(obj: object, tokenizer: TokenizerLike) -> int:
    updated = 0
    attrs = getattr(obj, "__dict__", None)
    if attrs is None:
        return updated

    for attr in _TOKENIZER_ATTRS:
        if attr not in attrs:
            continue
        current = getattr(obj, attr)
        if current is None or _is_tokenizer_like(current):
            setattr(obj, attr, tokenizer)
            updated += 1

    return updated


def replace_tokenizer_in_modules(
    modules: Iterable[nn.Module], tokenizer: TokenizerLike
) -> int:
    updated = 0
    for module in modules:
        updated += replace_tokenizer_attributes(module, tokenizer)
    return updated