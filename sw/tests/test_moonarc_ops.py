# -*- coding: utf-8 -*-
"""moonarc_ops 算子库测试：FP32 参考 vs numpy float64 对照 + FP8 路径误差界。

误差界全部由格式理论界推导（不放宽）：
  E4M3 RNE 相对误差 <= U = 2^-4；次规格化绝对误差 <= 2^-10；
  FP32 机器精度 E32 = 2^-24。fake_quant 先把输入视作 f32 再量化，
  故输入量化误差 |q(x)-x| <= U_EFF*|x|，U_EFF = U + 2*E32。
"""
import os
import sys
import unittest

import numpy as np

_SW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SW not in sys.path:
    sys.path.insert(0, _SW)

from moonarc_ops import (  # noqa: E402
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
from moonarc_quant import decode_e4m3, encode_e4m3, fake_quant  # noqa: E402

U = 2.0 ** -4          # E4M3 RNE 相对误差界
E32 = 2.0 ** -24       # FP32 机器精度
U_EFF = U + 2 * E32    # 含 f32 视图的输入量化相对误差界
SUB_ABS = 2.0 ** -10   # E4M3 次规格化绝对误差界


def rand_signed(rng, lo, hi, shape):
    v = rng.uniform(lo, hi, shape)
    return v * rng.choice(np.array([-1.0, 1.0]), size=shape)


def softmax64(x):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class TestOpsFP32Reference(unittest.TestCase):
    def test_matmul_fp32_matches_numpy_float64(self):
        rng = np.random.default_rng(10)
        a = rand_signed(rng, 0.25, 4.0, (8, 8))
        b = rand_signed(rng, 0.25, 4.0, (8, 8))
        ref = a @ b
        got = matmul_fp32(a, b)
        sum_abs = np.abs(a) @ np.abs(b)
        # FP32 点积舍入 <= 16*E32*sum|ab|（8 次加 + f32 输入转换）
        bound = 16 * E32 * sum_abs
        self.assertTrue(np.all(np.abs(got.astype(np.float64) - ref) <= bound))

    def test_add_fp32_matches_numpy(self):
        rng = np.random.default_rng(11)
        a = rand_signed(rng, 0.25, 4.0, (8, 8))
        b = rand_signed(rng, 0.25, 4.0, (8, 8))
        ref = a + b
        got = add_fp32(a, b)
        # f32 输入转换误差 <= E32*|x| 每操作数，加法舍入 <= E32*|a'+b'|：
        # |err| <= E32*(1+E32)*(|a|+|b|) + E32*|a+b|，抵消情形下不能写成相对界
        bound = E32 * (1 + E32) * (np.abs(a) + np.abs(b)) + E32 * np.abs(ref)
        self.assertTrue(np.all(np.abs(got.astype(np.float64) - ref) <= bound))

    def test_softmax_fp32_rows_sum_to_one(self):
        rng = np.random.default_rng(12)
        x = rand_signed(rng, 0.25, 2.0, (8, 8))
        p = softmax_fp32(x)
        np.testing.assert_allclose(p.sum(axis=-1), np.ones(8), rtol=0, atol=1e-6)

    def test_softmax_fp32_matches_float64_reference(self):
        rng = np.random.default_rng(13)
        x = rand_signed(rng, 0.25, 2.0, (8, 8))
        p = softmax_fp32(x)
        ref = softmax64(x)
        np.testing.assert_allclose(p.astype(np.float64), ref, rtol=1e-5, atol=1e-7)

    def test_rmsnorm_fp32_unit_rms(self):
        rng = np.random.default_rng(14)
        x = rand_signed(rng, 0.25, 4.0, (8, 8))
        y = rmsnorm_fp32(x)
        ms = np.mean(np.asarray(x, np.float64) ** 2, axis=-1)
        # mean(y^2) = mean(x^2) / (mean(x^2) + eps)
        expected = ms / (ms + 1e-5)
        np.testing.assert_allclose(
            np.mean(y.astype(np.float64) ** 2, axis=-1), expected, rtol=1e-5)

    def test_rmsnorm_fp32_matches_float64_reference(self):
        rng = np.random.default_rng(15)
        x = rand_signed(rng, 0.25, 4.0, (8, 8))
        y = rmsnorm_fp32(x)
        xf = np.asarray(x, np.float64)
        ref = xf / np.sqrt(np.mean(xf ** 2, axis=-1, keepdims=True) + 1e-5)
        np.testing.assert_allclose(y.astype(np.float64), ref, rtol=1e-5, atol=1e-7)


class TestOpsFP8Paths(unittest.TestCase):
    def test_matmul_fp8_error_within_theory_bound(self):
        rng = np.random.default_rng(20)
        a = rand_signed(rng, 0.25, 4.0, (8, 8))
        b = rand_signed(rng, 0.25, 4.0, (8, 8))
        ref = np.asarray(a, np.float64) @ np.asarray(b, np.float64)
        got = matmul_fp8(a, b).astype(np.float64)
        sum_abs = np.abs(np.asarray(a, np.float64)) @ np.abs(np.asarray(b, np.float64))
        # 输入量化：a̅=a(1+δa), |δa|<=U_EFF -> 乘积相对误差 <= 2U_EFF+U_EFF^2
        pre_err = (2 * U_EFF + U_EFF ** 2) * sum_abs + 16 * E32 * sum_abs
        # 输出 fake_quant：<= U*|y_pre| + 2^-10，|y_pre| <= |ref| + pre_err
        bound = pre_err + U * (np.abs(ref) + pre_err) + SUB_ABS
        self.assertTrue(np.all(np.abs(got - ref) <= bound))

    def test_add_fp8_error_within_theory_bound(self):
        rng = np.random.default_rng(21)
        a = rand_signed(rng, 0.25, 4.0, (8, 8))
        b = rand_signed(rng, 0.25, 4.0, (8, 8))
        a64 = np.asarray(a, np.float64)
        b64 = np.asarray(b, np.float64)
        ref = a64 + b64
        got = add_fp8(a, b).astype(np.float64)
        # 输入量化误差 <= U_EFF(|a|+|b|)；输出量化 <= U|a̅+b̅| + 2^-10
        in_err = U_EFF * (np.abs(a64) + np.abs(b64))
        bound = in_err + U * (np.abs(ref) + in_err) + SUB_ABS
        self.assertTrue(np.all(np.abs(got - ref) <= bound))

    def test_softmax_fp8_error_within_theory_bound(self):
        rng = np.random.default_rng(22)
        x = rand_signed(rng, 0.25, 2.0, (8, 8))
        x64 = np.asarray(x, np.float64)
        p_ref = softmax64(x64)
        p = softmax_fp8(x).astype(np.float64)
        # logit 扰动：输入量化 |δ|<=U_EFF*max|x| + softmax f32 舍入 eta
        eps = U_EFF * np.abs(x64).max() + 32 * E32 * (1 + np.abs(x64).max())
        # p̂/p ∈ [e^-2eps, e^2eps]（softmax 比值界）+ 输出量化 U*p̂ + 2^-10
        e2 = np.exp(2 * eps)
        bound = p_ref * (e2 - 1) + U * p_ref * e2 + SUB_ABS
        self.assertTrue(np.all(np.abs(p - p_ref) <= bound))

    def test_rmsnorm_fp8_error_within_theory_bound(self):
        rng = np.random.default_rng(23)
        x = rand_signed(rng, 0.25, 4.0, (8, 8))
        x64 = np.asarray(x, np.float64)
        ref = x64 / np.sqrt(np.mean(x64 ** 2, axis=-1, keepdims=True) + 1e-5)
        got = rmsnorm_fp8(x).astype(np.float64)
        # 一阶扰动推导（注：U_EFF 输入量化 + f32 计算 32*E32）：
        # q = 2U_EFF+U_EFF^2 -> r̂/r ∈ [sqrt(1-q), sqrt(1+q)]；
        # |y_pre - y| <= |y|*(u + 1 - s_lo)/s_lo；输出量化 <= U*(1+u)/s_lo*|y| + 2^-10
        u = U_EFF
        q = 2 * u + u ** 2
        s_lo = np.sqrt(1.0 - q)
        pre_rel = (u + 1.0 - s_lo) / s_lo
        out_rel = U * (1.0 + u) / s_lo
        bound = np.abs(ref) * (pre_rel + out_rel + 32 * E32) + SUB_ABS
        self.assertTrue(np.all(np.abs(got - ref) <= bound))


class TestFakeQuantHelper(unittest.TestCase):
    def test_fake_quant_array_matches_moonarc_quant(self):
        rng = np.random.default_rng(30)
        x = rand_signed(rng, -10.0, 10.0, (8, 8))
        got = fake_quant_array(x, "fp8")
        expected = np.array(fake_quant([float(v) for v in x.ravel()], "fp8"),
                            dtype=np.float32).reshape(8, 8)
        np.testing.assert_array_equal(got, expected)

    def test_fp8_outputs_are_e4m3_representable(self):
        rng = np.random.default_rng(31)
        a = rand_signed(rng, 0.25, 4.0, (8, 8))
        b = rand_signed(rng, 0.25, 4.0, (8, 8))
        results = [matmul_fp8(a, b), add_fp8(a, b),
                   softmax_fp8(rand_signed(rng, 0.25, 2.0, (8, 8))),
                   rmsnorm_fp8(a)]
        for res in results:
            for v in res.ravel():
                v = float(v)
                self.assertEqual(decode_e4m3(encode_e4m3(v)), v)


if __name__ == "__main__":
    unittest.main()
