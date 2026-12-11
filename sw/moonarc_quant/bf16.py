# -*- coding: utf-8 -*-
"""BF16 —— 精度回退通路（敏感层兜底）。

格式：1 位符号 + 8 位指数 + 7 位尾数 = float32 截断低 16 位尾数。
舍入：round-to-nearest-even（RNE），与 FP8 通路同口径。
"""
import struct


def to_bf16(x) -> float:
    """float -> BF16 舍入 -> 以 float 返回（低位尾数为 0 的 f32）。"""
    x = float(x)
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    # f32 尾数 23 位，BF16 保留高 7 位：低 16 位做 RNE
    lower = bits & 0xFFFF
    if lower > 0x8000 or (lower == 0x8000 and ((bits >> 16) & 1)):
        bits += 0x10000  # 进位可能溢出到指数，f32 编码天然正确处理
    bits &= 0xFFFF0000  # 清零低 16 位尾数 = 截断到 BF16 精度
    return struct.unpack(">f", struct.pack(">I", bits & 0xFFFFFFFF))[0]
