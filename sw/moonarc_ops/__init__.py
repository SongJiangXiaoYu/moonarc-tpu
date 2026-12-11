# -*- coding: utf-8 -*-
"""Moonarc 算子库（C0 软件栈）。

每个算子提供两条路径：
  *_fp32 —— FP32 参考实现（numpy），是精度对照基准；
  *_fp8  —— FP8 fake-quant 路径：输入/输出过 moonarc_quant.fake_quant('fp8')
            （RNE 舍入到 E4M3、饱和 ±448），中间计算 FP32。
FP8 路径的每一步误差均由格式理论界界定（E4M3 相对误差 <= 2^-4）。
"""
from .ops import (
    FP8_REL_BOUND,
    add_fp32,
    add_fp8,
    fake_quant_array,
    matmul_fp32,
    matmul_fp8,
    rmsnorm_fp32,
    rmsnorm_fp8,
    softmax_fp32,
    softmax_fp8,
)

__all__ = [
    "FP8_REL_BOUND",
    "add_fp32",
    "add_fp8",
    "fake_quant_array",
    "matmul_fp32",
    "matmul_fp8",
    "rmsnorm_fp32",
    "rmsnorm_fp8",
    "softmax_fp32",
    "softmax_fp8",
]
