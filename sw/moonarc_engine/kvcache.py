# -*- coding: utf-8 -*-
"""KV cache 原型：多 token 自回归 decode 的 KV 拼接与增量 matmul。

decode_incremental：逐 token 前向，K/V 行随步拼接进 KVCache，
    scores_i = q_i @ K[0..i]^T / sqrt(d_head)（增量 matmul，(1,d)@(d,t)），
    ctx_i = softmax(scores_i) @ V[0..i]。
decode_full_recompute：每步从头重算整个前缀（block_forward(x[:i+1]) 取最后一行），
    是增量路径的对照组。

两条路径数学上逐元素相同（同样的点积/softmax 公式），因此：
  * fp32 后端：差异只来自 numpy 对不同形状 matmul 的 FP32 累加顺序，
    量级 ~1e-7（单点积 k<=8 个 FP32 乘加，舍入误差 <= 8·eps·|点积|）；
  * fp8 后端：张量边界均 fake_quant 到 E4M3，且行点积与整矩阵点积的逐元素
    公式一致，理论上 bit-exact；即便 BLAS 分块不同导致 FP32 尾数差 1 ulp，
    RNE 到 E4M3 也至多翻转一次舍入方向 = 1 个 E4M3 ulp
    （相对 2^-3），测试按此上界断言。
"""
import numpy as np

from .block import (
    activation_fn,
    block_forward,
)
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

E4M3_ULP_REL = 2.0 ** -3   # E4M3 相对 ulp（含隐式位共 4 位有效数字）


class KVCache:
    """K/V 缓存：按 token 行拼接，值为 float32（fp8 路径下已是 E4M3 可表示值）。"""

    def __init__(self, d_model):
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        self.d_model = int(d_model)
        self.reset()

    def reset(self):
        self._k = np.zeros((0, self.d_model), dtype=np.float32)
        self._v = np.zeros((0, self.d_model), dtype=np.float32)

    def append(self, k, v):
        """拼接一个 token 的 K/V 行，(d,) 或 (1,d) 均可；返回缓存长度。"""
        kr = np.asarray(k, dtype=np.float32).reshape(1, self.d_model)
        vr = np.asarray(v, dtype=np.float32).reshape(1, self.d_model)
        self._k = np.concatenate([self._k, kr], axis=0)
        self._v = np.concatenate([self._v, vr], axis=0)
        return len(self)

    @property
    def keys(self):
        return self._k

    @property
    def values(self):
        return self._v

    def __len__(self):
        return self._k.shape[0]


def _token_projection(cfg, w, token, backend):
    """单 token：rmsnorm -> q/k/v（(1,d)）。返回 q,k,v。"""
    h = rmsnorm_fp32(token, cfg.eps) if backend == "fp32" else rmsnorm_fp8(token, cfg.eps)
    mm = matmul_fp32 if backend == "fp32" else matmul_fp8
    return mm(h, w.q), mm(h, w.k), mm(h, w.v)


def decode_incremental(cfg, w, x, backend="fp32"):
    """KV cache 增量 decode：逐 token，K/V 拼接 + 增量 matmul。返回 (s, d)。"""
    cfg.validate()
    x32 = np.asarray(x, dtype=np.float32)
    if x32.ndim != 2 or x32.shape[1] != cfg.d_model:
        raise ValueError(f"input shape {x32.shape} != (s, {cfg.d_model})")
    if backend not in ("fp32", "fp8"):
        raise ValueError("decode_incremental supports backends 'fp32'/'fp8' "
                         "(MTX tile 版见 moonarc_engine.mtx_backend.decode_with_cache)")
    fp32 = backend == "fp32"
    add = add_fp32 if fp32 else add_fp8
    mm = matmul_fp32 if fp32 else matmul_fp8
    fq = (lambda a: np.asarray(a, dtype=np.float32)) if fp32 else fake_quant_array

    cache = KVCache(cfg.d_model)
    outs = []
    for i in range(x32.shape[0]):
        token = x32[i:i + 1, :]
        q, k, v = _token_projection(cfg, w, token, backend)
        cache.append(k, v)                       # KV 拼接
        t = len(cache)
        scores = mm(q, cache.keys.T) * np.float32(cfg.score_scale)   # 增量 matmul
        # 单行 (1,t)：列 0..t-1 全部是历史/当前 token，无需掩码，仅过量化口径
        scores = fq(scores)
        attn = softmax_fp32(scores) if fp32 else softmax_fp8(scores)
        ctx = mm(attn, cache.values)
        a = mm(ctx, w.o)
        x2 = add(token, a)
        h2 = rmsnorm_fp32(x2, cfg.eps) if fp32 else rmsnorm_fp8(x2, cfg.eps)
        f1 = mm(h2, w.w1)
        g = fq(activation_fn(cfg, f1))
        f2 = mm(g, w.w2)
        outs.append(add(x2, f2))
    return np.concatenate(outs, axis=0)


def decode_full_recompute(cfg, w, x, backend="fp32"):
    """对照路径：每步对整个前缀从头重算（全量重算），取最后一行。返回 (s, d)。"""
    cfg.validate()
    x32 = np.asarray(x, dtype=np.float32)
    if x32.ndim != 2 or x32.shape[1] != cfg.d_model:
        raise ValueError(f"input shape {x32.shape} != (s, {cfg.d_model})")
    outs = []
    for i in range(x32.shape[0]):
        full = block_forward(cfg, w, x32[:i + 1, :], backend=backend)
        outs.append(full[-1:, :])
    return np.concatenate(outs, axis=0)
