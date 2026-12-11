# -*- coding: utf-8 -*-
"""统一量化接口：缩放 + fake-quant（量化-反量化闭环，供精度对照实验用）。

所有格式走同一 RNE 口径，保证误差对比公平：
    fake_quant(x, 'fp8')  -> decode(encode(x))
    fake_quant(x, 'bf16') -> to_bf16(x)
    fake_quant(x, 'int8') -> q * scale（scale 由 absmax_scale 计算）
"""
import math

from .bf16 import to_bf16
from .fp8 import decode_e4m3, encode_e4m3
from .int8 import quantize_int8_symmetric


def absmax_scale(values) -> float:
    """返回 absmax/127 缩放因子（全张量标量版）。"""
    m = max((abs(float(v)) for v in values), default=0.0)
    return m / 127.0 if m > 0 else 0.0


def absmax_scale_per_channel(groups) -> list:
    """按组（如每输出通道）返回 absmax/127 缩放因子列表。"""
    return [absmax_scale(g) for g in groups]


def fake_quant(values, fmt: str, scale: float | None = None):
    """量化-反量化闭环，返回浮点列表。fmt: 'fp8' | 'bf16' | 'int8'"""
    if fmt == "fp8":
        return [decode_e4m3(encode_e4m3(v)) for v in values]
    if fmt == "bf16":
        return [to_bf16(v) for v in values]
    if fmt == "int8":
        s = absmax_scale(values) if scale is None else float(scale)
        qs = quantize_int8_symmetric(values, s)
        return [q * s for q in qs]
    raise ValueError(f"unknown fmt: {fmt}")
