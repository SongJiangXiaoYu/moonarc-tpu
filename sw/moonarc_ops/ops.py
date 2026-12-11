# -*- coding: utf-8 -*-
"""matmul / softmax / rmsnorm / elementwise add 的 FP32 参考实现与 FP8 fake-quant 路径。

约定：
  * 所有函数接受 array-like，返回 numpy float32 数组（FP8 路径返回值均可被
    E4M3 精确表示，即 decode(encode(v)) == v）。
  * rmsnorm 无仿射权重（gain=1）：y = x / sqrt(mean(x^2, axis=-1) + eps)，
    eps = RMSNORM_EPS，与 ISA 模拟器 BUILTIN RMSNORM 语义一致。
  * softmax/rmsnorm 均按最后一维（行）计算，与 MTX tile 的 8 元素行语义一致。
  * FP8 路径的量化统一走 moonarc_quant.fake_quant('fp8')（RNE、饱和 ±448）。
"""
import numpy as np

from moonarc_quant import fake_quant

FP8_REL_BOUND = 2.0 ** -4   # E4M3 RNE 相对误差上界（3+1 位有效数字）
FP8_MIN_SUB = 2.0 ** -9     # E4M3 次规格化网格
FP8_SUB_ABS_ERR = 2.0 ** -10  # 次规格化区间绝对误差上界（半个网格）
RMSNORM_EPS = 1e-5


def fake_quant_array(arr, fmt="fp8"):
    """对数组逐元素 fake_quant（量化-反量化闭环），保持形状，返回 float32。"""
    a = np.asarray(arr)
    flat = [float(v) for v in a.ravel()]
    out = fake_quant(flat, fmt)
    return np.asarray(out, dtype=np.float32).reshape(a.shape)


# ---------------------------------------------------------------- matmul

def matmul_fp32(a, b):
    """FP32 矩阵乘参考实现。"""
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    return np.matmul(a32, b32)


def matmul_fp8(a, b):
    """FP8 路径：输入 fake_quant 到 E4M3，FP32 累加，输出 fake_quant 到 E4M3。

    对应硬件通路：TLOAD（E4M3 输入）→ TMMACC（FP32 累加）→ TCONV（RNE 回 E4M3）。
    """
    aq = fake_quant_array(a, "fp8")
    bq = fake_quant_array(b, "fp8")
    y = matmul_fp32(aq, bq)
    return fake_quant_array(y, "fp8")


# ---------------------------------------------------------------- add

def add_fp32(a, b):
    """FP32 逐元素加参考实现。"""
    return np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32)


def add_fp8(a, b):
    """FP8 路径：输入 fake_quant，FP32 相加（E4M3+E4M3 精确），输出 fake_quant。"""
    aq = fake_quant_array(a, "fp8")
    bq = fake_quant_array(b, "fp8")
    return fake_quant_array(add_fp32(aq, bq), "fp8")


# ---------------------------------------------------------------- softmax

def softmax_fp32(x):
    """FP32 行 softmax（数值稳定：减行最大值）。"""
    x32 = np.asarray(x, dtype=np.float32)
    m = np.max(x32, axis=-1, keepdims=True)
    e = np.exp(x32 - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def softmax_fp8(x):
    """FP8 路径：输入 fake_quant → FP32 softmax → 输出 fake_quant。"""
    xq = fake_quant_array(x, "fp8")
    return fake_quant_array(softmax_fp32(xq), "fp8")


# ---------------------------------------------------------------- rmsnorm

def rmsnorm_fp32(x, eps=RMSNORM_EPS):
    """FP32 行 RMSNorm（无权重）：y = x / sqrt(mean(x^2, axis=-1) + eps)。"""
    x32 = np.asarray(x, dtype=np.float32)
    ms = np.mean(x32 * x32, axis=-1, keepdims=True)
    r = np.sqrt(ms + np.float32(eps))
    return x32 / r


def rmsnorm_fp8(x, eps=RMSNORM_EPS):
    """FP8 路径：输入 fake_quant → FP32 rmsnorm → 输出 fake_quant。"""
    xq = fake_quant_array(x, "fp8")
    return fake_quant_array(rmsnorm_fp32(xq, eps), "fp8")
