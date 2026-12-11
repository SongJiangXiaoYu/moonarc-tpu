# -*- coding: utf-8 -*-
"""moonarc_engine 测试：MTX/FP8 路径 vs FP32 参考的误差界、KV cache 一致性。

阈值依据（误差传播推导，详见 moonarc_engine/block.py 模块 docstring）：
  1. E4M3 RNE 单次量化：规格化数相对误差 <= u = 2^-4（moonarc_ops.FP8_REL_BOUND）；
     RNE 误差零均值、近似均匀 ±ulp/2，RMS ≈ (2^-4)/sqrt(3) ≈ 0.036（相对）。
  2. k=8 点积带随机符号相消：Σ|a_i b_i| / |y| ≈ (2/pi)·sqrt(k) ≈ 1.8，
     输入+输出两次量化的相对 RMS 误差 ≈ sqrt(2)·0.036·1.8 ≈ 0.09 / matmul。
  3. block 内 6 段量化级联经残差结构 out = x + Δ 稀释后，实测（8 个种子）
     相对 L2 误差 0.084–0.13，1-cos ≈ eps²/2 -> cos 0.9915–0.9965。
     断言 cos > 0.99：既是任务指定量级，也是上述推导（eps ≲ 0.15 时
     1-cos ≲ 0.011）的保守下界。
  4. MTX 路径与 FP8 路径张量边界量化点逐级一致（见 moonarc_engine/mtx_backend.py），
     仅 TMMACC 定序 FP32 累加与 numpy 累加顺序有 ~1e-7 尾数差，至多翻转一次
     RNE 舍入方向 = 1 个 E4M3 ulp（相对 2^-3）。断言 max_abs <= 2^-3·max|ref|，
     实测逐 bit 一致（0.0）。
  5. KV cache 增量 decode 与全量重算公式逐元素相同：fp32 只差 numpy 对不同
     形状 matmul 的 FP32 累加顺序（实测 <= 2e-6，断言 < 1e-5）；fp8 路径
     同样按 1 个 E4M3 ulp 界断言（实测 0.0）。
"""
import unittest

import numpy as np

from moonarc_engine import (
    KVCache,
    BlockConfig,
    block_forward,
    cosine_similarity,
    decode_full_recompute,
    decode_incremental,
    decode_with_cache,
    make_inputs,
    make_weights,
)
from moonarc_engine.block import gelu, silu

E4M3_ULP_REL = 2.0 ** -3
SEEDS = (1, 7, 42, 1234, 20260403, 99991, 31206, 777)


def ulp_bound(ref):
    return E4M3_ULP_REL * float(np.max(np.abs(np.asarray(ref, dtype=np.float64))))


class TestBlockPaths(unittest.TestCase):
    """FP32 参考 / FP8 / MTX 三条路径的输出误差界。"""

    def setUp(self):
        self.cfg = BlockConfig()
        self.w = make_weights(self.cfg, seed=1234)
        self.x = make_inputs(self.cfg, 8, seed=1234)

    def test_reference_block_shape_finite_deterministic(self):
        o1 = block_forward(self.cfg, self.w, self.x, "fp32")
        o2 = block_forward(self.cfg, self.w, self.x, "fp32")
        self.assertEqual(o1.shape, (8, self.cfg.d_model))
        self.assertTrue(np.all(np.isfinite(o1)))
        self.assertTrue(np.array_equal(o1, o2), "same seed must be bit-deterministic")

    def test_fp8_path_cosine_above_0_99_across_seeds(self):
        # 推导见模块 docstring：eps ≲ 0.15 -> 1-cos ≈ eps²/2 ≲ 0.011 -> cos > 0.99
        for seed in SEEDS:
            w = make_weights(self.cfg, seed=seed)
            x = make_inputs(self.cfg, 8, seed=seed)
            ref = block_forward(self.cfg, w, x, "fp32")
            out = block_forward(self.cfg, w, x, "fp8")
            cos = cosine_similarity(out, ref)
            rel = np.linalg.norm((out - ref).astype(np.float64)) / np.linalg.norm(
                ref.astype(np.float64))
            self.assertGreater(cos, 0.99, f"seed={seed} cos={cos}")
            self.assertLess(float(rel), 0.2, f"seed={seed} rel_l2={rel}")

    def test_mtx_path_cosine_above_0_99_vs_fp32(self):
        for seed in SEEDS:
            w = make_weights(self.cfg, seed=seed)
            x = make_inputs(self.cfg, 8, seed=seed)
            ref = block_forward(self.cfg, w, x, "fp32")
            out = block_forward(self.cfg, w, x, "mtx")
            cos = cosine_similarity(out, ref)
            self.assertGreater(cos, 0.99, f"seed={seed} cos={cos}")
            self.assertEqual(out.shape, (8, self.cfg.d_model))

    def test_mtx_path_within_one_e4m3_ulp_of_fp8(self):
        # 张量边界量化点逐级一致；仅累加顺序 FP32 尾数差，<= 1 个 E4M3 ulp
        for seed in SEEDS:
            w = make_weights(self.cfg, seed=seed)
            x = make_inputs(self.cfg, 8, seed=seed)
            ref8 = block_forward(self.cfg, w, x, "fp8")
            out = block_forward(self.cfg, w, x, "mtx")
            diff = float(np.max(np.abs(out - ref8)))
            self.assertLessEqual(diff, ulp_bound(ref8) + 1e-12,
                                 f"seed={seed} max_abs={diff}")
            self.assertGreater(cosine_similarity(out, ref8), 0.999, f"seed={seed}")

    def test_causal_mask_no_future_leakage(self):
        # 未来 token 扰动不得影响历史位置输出（掩码 -inf -> softmax 权重精确 0）
        x2 = self.x.copy()
        x2[5:, :] += 100.0
        o1 = block_forward(self.cfg, self.w, self.x, "fp32")
        o2 = block_forward(self.cfg, self.w, x2, "fp32")
        self.assertTrue(np.array_equal(o1[:5], o2[:5]),
                        "future tokens must not change past outputs")

    def test_gelu_activation_paths_agree(self):
        cfg = BlockConfig(activation="gelu")
        w = make_weights(cfg, seed=2026)
        x = make_inputs(cfg, 8, seed=2026)
        ref = block_forward(cfg, w, x, "fp32")
        out8 = block_forward(cfg, w, x, "fp8")
        outm = block_forward(cfg, w, x, "mtx")
        self.assertGreater(cosine_similarity(out8, ref), 0.99)
        self.assertGreater(cosine_similarity(outm, ref), 0.99)

    def test_tile_constraints_enforced(self):
        w16 = make_weights(BlockConfig(d_model=16, d_ff=16), seed=1)
        with self.assertRaises(ValueError):
            block_forward(BlockConfig(d_model=16, d_ff=16), w16,
                          np.zeros((8, 16), np.float32), "mtx")
        with self.assertRaises(ValueError):
            block_forward(self.cfg, self.w, np.zeros((9, 8), np.float32), "mtx")
        with self.assertRaises(ValueError):
            block_forward(BlockConfig(activation="swish"), self.w, self.x, "fp32")


class TestKVCache(unittest.TestCase):
    """KV cache 拼接 / 增量 matmul 与全量重算的一致性。"""

    def setUp(self):
        self.cfg = BlockConfig()
        self.w = make_weights(self.cfg, seed=1234)
        self.x = make_inputs(self.cfg, 8, seed=1234)

    def test_kv_cache_append_shapes_and_reset(self):
        cache = KVCache(self.cfg.d_model)
        for i in range(5):
            self.assertEqual(cache.append(self.x[i], self.x[i] * 0.5), i + 1)
        self.assertEqual(len(cache), 5)
        self.assertEqual(cache.keys.shape, (5, self.cfg.d_model))
        self.assertEqual(cache.values.shape, (5, self.cfg.d_model))
        self.assertTrue(np.array_equal(cache.keys[3], self.x[3]))
        cache.reset()
        self.assertEqual(len(cache), 0)

    def test_kv_incremental_matches_full_recompute_fp32(self):
        inc = decode_incremental(self.cfg, self.w, self.x, "fp32")
        full = decode_full_recompute(self.cfg, self.w, self.x, "fp32")
        diff = float(np.max(np.abs(inc - full)))
        self.assertLess(diff, 1e-5,
                        "identical math; only numpy FP32 accumulation order differs")

    def test_kv_incremental_matches_full_recompute_fp8(self):
        inc = decode_incremental(self.cfg, self.w, self.x, "fp8")
        full = decode_full_recompute(self.cfg, self.w, self.x, "fp8")
        diff = float(np.max(np.abs(inc - full)))
        self.assertLessEqual(diff, ulp_bound(full) + 1e-12, f"max_abs={diff}")

    def test_kv_incremental_matches_parallel_forward(self):
        # 因果注意力下逐 token decode 应等于整段并行前向
        par32 = block_forward(self.cfg, self.w, self.x, "fp32")
        inc32 = decode_incremental(self.cfg, self.w, self.x, "fp32")
        self.assertLess(float(np.max(np.abs(inc32 - par32))), 1e-5)
        par8 = block_forward(self.cfg, self.w, self.x, "fp8")
        inc8 = decode_incremental(self.cfg, self.w, self.x, "fp8")
        self.assertLessEqual(float(np.max(np.abs(inc8 - par8))), ulp_bound(par8) + 1e-12)

    def test_mtx_kv_decode_consistent(self):
        # tile 化 MTX 增量 decode：与 MTX 整块前向一致（同为 E4M3 通路）
        mtx_fwd = block_forward(self.cfg, self.w, self.x, "mtx")
        mtx_dec = decode_with_cache(self.cfg, self.w, self.x)
        self.assertLessEqual(float(np.max(np.abs(mtx_dec - mtx_fwd))),
                             ulp_bound(mtx_fwd) + 1e-12)
        inc8 = decode_incremental(self.cfg, self.w, self.x, "fp8")
        self.assertLessEqual(float(np.max(np.abs(mtx_dec - inc8))),
                             ulp_bound(inc8) + 1e-12)
        inc32 = decode_incremental(self.cfg, self.w, self.x, "fp32")
        self.assertGreater(cosine_similarity(mtx_dec, inc32), 0.99)

    def test_incremental_decode_matches_prefixes(self):
        # 增量 decode 第 i 行 == 对前缀 x[:i+1] 全量前向的最后一行
        inc = decode_incremental(self.cfg, self.w, self.x, "fp32")
        for i in range(self.x.shape[0]):
            prefix = block_forward(self.cfg, self.w, self.x[:i + 1], "fp32")
            self.assertLess(float(np.max(np.abs(inc[i] - prefix[-1]))), 1e-5, f"i={i}")


class TestActivationMath(unittest.TestCase):
    def test_silu_gelu_basic_values(self):
        self.assertAlmostEqual(float(silu(np.float32(0.0))), 0.0, places=6)
        self.assertAlmostEqual(float(silu(np.float32(1.0))),
                               1.0 / (1.0 + np.exp(-1.0)), places=5)
        self.assertAlmostEqual(float(gelu(np.float32(0.0))), 0.0, places=6)
        self.assertGreater(float(gelu(np.float32(2.0))), 1.9)


if __name__ == "__main__":
    unittest.main()
