# -*- coding: utf-8 -*-
"""Moonarc 量化工具链核心（C0 阶段）。

数值格式地基：FP8 E4M3（主力）/ BF16（精度回退）/ INT8（敏感层兜底）。
设计原则：编解码 bit-exact、零依赖（仅标准库），numpy 仅用于测试基准。
"""
from .fp8 import decode_e4m3, encode_e4m3
from .bf16 import to_bf16
from .int8 import quantize_int8_symmetric
from .quantize import fake_quant, absmax_scale

__all__ = [
    "encode_e4m3", "decode_e4m3", "to_bf16",
    "quantize_int8_symmetric", "fake_quant", "absmax_scale",
]
