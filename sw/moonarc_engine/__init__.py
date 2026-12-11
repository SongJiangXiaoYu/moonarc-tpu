# -*- coding: utf-8 -*-
"""Moonarc 推理引擎原型（Transformer block 级）。

三条执行路径（同一 block 语义）：
  * FP32 参考（moonarc_ops *_fp32）；
  * FP8 fake-quant（moonarc_ops *_fp8，张量边界与 MTX 路径逐级对齐）；
  * MTX sim（moonarc_compiler 编译 -> moonarc_isa 执行，tile 化 8x8）。

另含 KV cache 原型（多 token 自回归 decode 的 KV 拼接与增量 matmul）。
"""
from .block import (
    FP8_MASK,
    BlockConfig,
    Weights,
    activation_fn,
    block_forward,
    cosine_similarity,
    gelu,
    make_inputs,
    make_weights,
    silu,
)
from .kvcache import KVCache, decode_full_recompute, decode_incremental
from .mtx_backend import MATMULS_PER_BLOCK, decode_with_cache, mtx_block_forward

__all__ = [
    "BlockConfig",
    "Weights",
    "make_weights",
    "make_inputs",
    "block_forward",
    "cosine_similarity",
    "silu",
    "gelu",
    "activation_fn",
    "FP8_MASK",
    "KVCache",
    "decode_incremental",
    "decode_full_recompute",
    "mtx_block_forward",
    "decode_with_cache",
    "MATMULS_PER_BLOCK",
]
