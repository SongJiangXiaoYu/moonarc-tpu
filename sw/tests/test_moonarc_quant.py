# -*- coding: utf-8 -*-
"""moonarc_quant 单元测试：FP8 E4M3 / BF16 / INT8 量化闭环。

验证口径（对齐 docs/数值格式规范）：
- FP8 E4M3 与 numpy.float8_e4m3fn（OCP 参考实现）逐码位一致；
- 舍入一律 RNE；溢出饱和 ±448；NaN/inf 处理明确；
- fake-quant 误差在格式理论界内。
"""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from moonarc_quant import (absmax_scale, decode_e4m3, encode_e4m3,
                           fake_quant, quantize_int8_symmetric, to_bf16)

try:
    import numpy as np
    import ml_dtypes
    HAS_NUMPY = hasattr(ml_dtypes, "float8_e4m3fn")
except ImportError:
    HAS_NUMPY = False


class TestFP8E4M3(unittest.TestCase):
    def test_special_values(self):
        self.assertEqual(encode_e4m3(0.0), 0x00)
        self.assertEqual(encode_e4m3(-0.0), 0x80)
        self.assertEqual(encode_e4m3(448.0), 0x7E)      # 最大有限值
        self.assertEqual(encode_e4m3(-448.0), 0xFE)
        self.assertTrue(math.isnan(decode_e4m3(0x7F)))  # NaN 码
        self.assertTrue(math.isnan(decode_e4m3(0xFF)))

    def test_saturation(self):
        self.assertEqual(encode_e4m3(1e9), 0x7E)        # 溢出饱和
        self.assertEqual(encode_e4m3(-1e9), 0xFE)
        self.assertEqual(encode_e4m3(float("inf")), 0x7E)
        self.assertTrue(math.isnan(encode_e4m3(float("nan")) * 0 + decode_e4m3(encode_e4m3(float("nan")))))

    def test_roundtrip_all_codes(self):
        """256 个码位：解码后再编码必须回到同一码位（定点性质）。"""
        for code in range(256):
            if code in (0x7F, 0xFF):
                continue
            v = decode_e4m3(code)
            self.assertEqual(encode_e4m3(v), code, f"code=0x{code:02X}")

    def test_roundtrip_error_bound(self):
        """随机值往返误差 <= 1/2 ulp（E4M3 尾数 3 位）。"""
        rng = random.Random(20261204)
        for _ in range(10000):
            x = rng.uniform(-2000, 2000) * rng.choice([1.0, 1e-3, 1e3])
            if abs(x) > 448:
                continue
            y = decode_e4m3(encode_e4m3(x))
            # 1/2 ulp 上界：|x|*2^-4（规格化），绝对下界 2^-10（次规格化）
            tol = max(abs(x) * 2 ** -4, 2 ** -10)
            self.assertLessEqual(abs(y - x), tol * 1.0000001)

    @unittest.skipUnless(HAS_NUMPY, "ml_dtypes not available")
    def test_matches_numpy_reference(self):
        """与 ml_dtypes.float8_e4m3fn（OCP/JAX 参考）逐码位一致。"""
        e4 = ml_dtypes.float8_e4m3fn
        for code in range(256):
            ours = decode_e4m3(code)
            theirs = float(np.array([np.uint8(code)]).view(e4)[0])
            if math.isnan(ours) and math.isnan(theirs):
                continue
            self.assertEqual(ours, theirs, f"code=0x{code:02X}")

    @unittest.skipUnless(HAS_NUMPY, "ml_dtypes not available")
    def test_encode_matches_numpy_cast(self):
        """随机值：本编码器与 ml_dtypes 的 f32->e4m3 转换一致（同 RNE）。"""
        e4 = ml_dtypes.float8_e4m3fn
        rng = np.random.default_rng(20261204)
        xs = rng.uniform(-600, 600, size=20000).astype(np.float32)
        refs = xs.astype(e4).view(np.uint8)
        for x, refb in zip(xs, refs):
            ours = encode_e4m3(float(x))
            theirs = int(refb)
            if theirs in (0x7F, 0xFF):  # 参考实现对溢出产生 NaN 码，容忍该差异（本编码器饱和）
                continue
            self.assertEqual(ours, theirs, f"x={x}")


class TestBF16(unittest.TestCase):
    def test_exact_values_unchanged(self):
        for v in [0.0, -0.0, 1.0, -2.5, 256.0, 0.5]:
            self.assertEqual(to_bf16(v), v)

    def test_roundtrip_error_bound(self):
        rng = random.Random(20261204)
        for _ in range(5000):
            x = rng.uniform(-1e6, 1e6)
            y = to_bf16(x)
            tol = max(abs(x) * 2 ** -8, 2 ** -149)  # BF16 尾数 7 位
            self.assertLessEqual(abs(y - x), tol * 1.0000001)

    def test_rne(self):
        # f32 尾数低位恰好一半时向偶数舍入
        a = math.nextafter(1.0, 2.0)   # 1.0 + 2^-23
        # 1.0 的 BF16 邻居是 1.0 + 2^-7；构造尾数中点
        mid = 1.0 + 2 ** -8            # 1.0 与 1+2^-7 的中点
        self.assertEqual(to_bf16(mid), 1.0)          # 向偶
        mid2 = (1.0 + 2 ** -7) + 2 ** -8             # 1+2^-7 与 1+2^-6 的中点
        self.assertEqual(to_bf16(mid2), 1.0 + 2 ** -6)  # 向偶（尾数 2 为偶）


class TestINT8(unittest.TestCase):
    def test_zero_scale(self):
        self.assertEqual(quantize_int8_symmetric([1.0, -2.0], 0.0), [0, 0])

    def test_clamp(self):
        self.assertEqual(quantize_int8_symmetric([10.0], 0.01), [127])
        self.assertEqual(quantize_int8_symmetric([-10.0], 0.01), [-127])

    def test_roundtrip_error_bound(self):
        rng = random.Random(20261204)
        vals = [rng.uniform(-5, 5) for _ in range(2000)]
        scale = absmax_scale(vals)
        out = fake_quant(vals, "int8", scale)
        for x, y in zip(vals, out):
            self.assertLessEqual(abs(y - x), scale * 0.5 + 1e-12)  # 1/2 quant step


class TestFakeQuant(unittest.TestCase):
    def test_fp8_error_vs_bf16(self):
        """FP8 误差应显著大于 BF16（验证两条通路独立工作、量级合理）。"""
        rng = random.Random(20261204)
        vals = [rng.uniform(-10, 10) for _ in range(1000)]
        e8 = max(abs(a - b) for a, b in zip(vals, fake_quant(vals, "fp8")))
        e16 = max(abs(a - b) for a, b in zip(vals, fake_quant(vals, "bf16")))
        self.assertGreater(e8, e16)

    def test_unknown_fmt(self):
        with self.assertRaises(ValueError):
            fake_quant([1.0], "fp4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
