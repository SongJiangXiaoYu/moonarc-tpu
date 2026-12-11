# -*- coding: utf-8 -*-
"""Transformer block 参考实现（FP32 / FP8 fake-quant 两条路径）。

块结构（pre-norm，单头，无 bias，rmsnorm 无 gain，与 moonarc_ops 语义一致）：
    h   = rmsnorm(x)
    q,k,v = h @ Wq, h @ Wk, h @ Wv
    scores = (q @ k^T) / sqrt(d_head)，因果掩码
    attn = softmax(scores)          （按行）
    a   = (attn @ v) @ Wo
    x2  = x + a                     （残差 1）
    h2  = rmsnorm(x2)
    f1  = h2 @ W1
    g   = act(f1)                   （silu / gelu，逐元素）
    out = x2 + (g @ W2)             （残差 2）

三条路径：
  * 'fp32' —— moonarc_ops 的 *_fp32 参考实现（精度对照基准）；
  * 'fp8'  —— moonarc_ops 的 *_fp8 fake-quant 路径，宿主步骤（缩放/掩码/激活）
              也过 fake_quant_array，使张量边界与 MTX 路径逐级对齐；
  * 'mtx'  —— 同一 block 编译为 MTX 指令在 moonarc_isa 上执行（moonarc_engine.mtx_backend）。

误差传播推导（测试阈值的依据）：
  1. 单次 E4M3 RNE 量化：规格化数相对误差 <= u = 2^-4（moonarc_ops.FP8_REL_BOUND），
     次规格化绝对误差 <= 2^-10。
  2. RNE 误差零均值、近似均匀分布于 ±ulp/2，标准差 ≈ (2^-4)/sqrt(3) ≈ 0.036（相对）。
     长度 k=8 点积的输出相对误差标准差 ≈ sqrt(2)·0.036/sqrt(8) ≈ 0.018
     （输入与输出各一次量化，误差按随机游走合成）。
  3. 一个 block 约 6 个量化级联段（qkv、qk^T、softmax、attn·v、out、mlp×2），
     且残差结构 out = x + Δ 使误差被残差主干稀释；按正交合成
     ε_out ≈ sqrt(Σ (0.018·gain_i)^2) ≲ 0.05。
  4. 方向误差与相对幅度误差同阶：1 - cos ≈ ε_perp²/2，故
     cos(ŷ, y) ≈ 1 - 0.001 ≈ 0.999。测试取保守阈值 cos > 0.99
     （最坏情况误差对齐上界 ~u×级联数 ≈ 0.4 是悲观天花板，RNE 实际零均值
     使其不可达；阈值 0.99 同时覆盖 MTX 路径 TMMACC 定序累加与 numpy 累加
     顺序不同带来的 FP32 级噪声，该噪声 ~1e-7 量级，远低于 E4M3 网格）。
"""
from dataclasses import dataclass

import numpy as np

from moonarc_ops import (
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

FP8_MASK = -448.0        # E4M3 可精确表示的最小饱和值，用作掩码（exp 下溢为 0）
FP32_MASK = float("-inf")


@dataclass(frozen=True)
class BlockConfig:
    """block 维度配置。MTX 路径要求 d_model == d_ff == 8（8x8 tile 对齐）。"""
    d_model: int = 8
    d_ff: int = 8
    activation: str = "silu"      # 'silu' | 'gelu'
    eps: float = 1e-5

    @property
    def head_dim(self):
        return self.d_model        # 单头

    @property
    def score_scale(self):
        return 1.0 / float(np.sqrt(np.float32(self.head_dim)))

    def validate(self):
        if self.d_model <= 0 or self.d_ff <= 0:
            raise ValueError("d_model/d_ff must be positive")
        if self.activation not in ("silu", "gelu"):
            raise ValueError(f"unknown activation: {self.activation!r}")
        return self


@dataclass
class Weights:
    """block 权重：Wq/Wk/Wv/Wo (d,d)，W1 (d,d_ff)，W2 (d_ff,d)。"""
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    o: np.ndarray
    w1: np.ndarray
    w2: np.ndarray


def make_weights(cfg, seed=0, scale=0.5):
    """固定种子生成正态随机权重（float32），基准可重复。"""
    cfg.validate()
    rng = np.random.default_rng(int(seed))
    d, ff = cfg.d_model, cfg.d_ff

    def g(rows, cols):
        return rng.normal(0.0, scale, size=(rows, cols)).astype(np.float32)

    return Weights(q=g(d, d), k=g(d, d), v=g(d, d), o=g(d, d), w1=g(d, ff), w2=g(ff, d))


def make_inputs(cfg, n_tokens, seed=0, scale=1.0):
    """固定种子生成输入 token 序列 (n_tokens, d_model)（float32）。"""
    cfg.validate()
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    rng = np.random.default_rng(int(seed) + 10007)
    return rng.normal(0.0, scale, size=(n_tokens, cfg.d_model)).astype(np.float32)


# ---------------------------------------------------------------- 激活（宿主逐元素）
def silu(x):
    x32 = np.asarray(x, dtype=np.float32)
    return np.float32(x32 * (1.0 / (1.0 + np.exp(np.float32(-x32)))))


def gelu(x):
    """tanh 近似 GELU（float32）。"""
    x32 = np.asarray(x, dtype=np.float32)
    c = np.float32(np.sqrt(2.0 / np.pi))
    inner = np.float32(c * np.float32(x32 + np.float32(0.044715) * np.float32(x32 ** 3)))
    return np.float32(np.float32(0.5) * np.float32(x32) *
                      np.float32(1.0 + np.tanh(inner)))


def activation_fn(cfg, x):
    return silu(x) if cfg.activation == "silu" else gelu(x)


# ---------------------------------------------------------------- 掩码
def causal_mask(scores, n_real, neg):
    """因果掩码 + padding 列掩码。

    scores: (rows, cols) rows >= n_real, cols >= n_real；行 i 只允许看列 0..i。
    行 >= n_real 为 padding 行，全部置 neg（其输出为 don't-care）。
    """
    s = np.array(scores, dtype=np.float32, copy=True)
    if s.ndim != 2:
        raise ValueError("scores must be 2-D")
    if s.shape[0] < n_real or s.shape[1] < n_real:
        raise ValueError("scores smaller than n_real")
    for i in range(n_real):
        s[i, i + 1:n_real] = neg      # 未来 token
        s[i, n_real:] = neg           # padding 列
    if n_real < s.shape[0]:
        s[n_real:, :] = neg           # padding 行
    return s


# ---------------------------------------------------------------- FP32 参考路径
def _forward_fp32(cfg, w, x):
    x32 = np.asarray(x, dtype=np.float32)
    h = rmsnorm_fp32(x32, cfg.eps)
    q = matmul_fp32(h, w.q)
    k = matmul_fp32(h, w.k)
    v = matmul_fp32(h, w.v)
    scores = matmul_fp32(q, k.T) * np.float32(cfg.score_scale)
    scores = causal_mask(scores, x32.shape[0], FP32_MASK)
    attn = softmax_fp32(scores)
    a = matmul_fp32(matmul_fp32(attn, v), w.o)
    x2 = add_fp32(x32, a)
    h2 = rmsnorm_fp32(x2, cfg.eps)
    f1 = matmul_fp32(h2, w.w1)
    g = activation_fn(cfg, f1).astype(np.float32)
    f2 = matmul_fp32(g, w.w2)
    return add_fp32(x2, f2)


# ---------------------------------------------------------------- FP8 fake-quant 路径
def _forward_fp8(cfg, w, x):
    """与 MTX 路径逐级对齐的 FP8 fake-quant 路径（张量边界量化点一致）。"""
    x32 = np.asarray(x, dtype=np.float32)
    h = rmsnorm_fp8(x32, cfg.eps)
    q = matmul_fp8(h, w.q)
    k = matmul_fp8(h, w.k)
    v = matmul_fp8(h, w.v)
    scores = fake_quant_array(matmul_fp8(q, k.T) * np.float32(cfg.score_scale))
    scores = fake_quant_array(causal_mask(scores, x32.shape[0], FP8_MASK))
    attn = softmax_fp8(scores)
    a = matmul_fp8(matmul_fp8(attn, v), w.o)
    x2 = add_fp8(x32, a)
    h2 = rmsnorm_fp8(x2, cfg.eps)
    f1 = matmul_fp8(h2, w.w1)
    g = fake_quant_array(activation_fn(cfg, f1))
    f2 = matmul_fp8(g, w.w2)
    return add_fp8(x2, f2)


# ---------------------------------------------------------------- 统一入口
def block_forward(cfg, w, x, backend="fp32"):
    """Transformer block 前向。backend ∈ {'fp32','fp8','mtx'}，返回 (s, d_model)。"""
    cfg.validate()
    x32 = np.asarray(x, dtype=np.float32)
    if x32.ndim != 2 or x32.shape[1] != cfg.d_model:
        raise ValueError(f"input shape {x32.shape} != (s, {cfg.d_model})")
    if backend == "fp32":
        return _forward_fp32(cfg, w, x32)
    if backend == "fp8":
        return _forward_fp8(cfg, w, x32)
    if backend == "mtx":
        from .mtx_backend import mtx_block_forward
        return mtx_block_forward(cfg, w, x32)
    raise ValueError(f"unknown backend: {backend!r}")


def cosine_similarity(a, b):
    """展平后余弦相似度（float64 计算，返回 python float，截断到 [-1,1]）。"""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        raise ValueError("zero-norm vector")
    cos = float(np.dot(va, vb) / (na * nb))
    return max(-1.0, min(1.0, cos))   # 纯浮点舍入可越过 ±1 一丁点
