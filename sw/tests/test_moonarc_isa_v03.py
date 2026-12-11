# -*- coding: utf-8 -*-
"""ISA v0.3 TSILU 单元测试：编码/解码 + 逐 bit 语义（docs/ISA-Moonarc-v0.3.md §2.1.4）。

覆盖 CR-2026-002：
  * TSILU 编码 funct3=111 / funct7=1 / rd=Td(0-7) / rs1=Ts(0-7) / rs2 忽略=0，
    其余 funct7 非法 trap；
  * 逐元素链（每步单次 FP32 RNE）：x=dec(T[s][i][j])；e=expf(FP32_RNE(-x))；
    s=FP32_RNE(e+1)；q=recip(s)；y=FP32_RNE(x*q)；T[d][i][j]=FP8_RNE(y)
    （RNE、饱和 ±448、NaN->0x7F）；
  * 特例：x=NaN->0x7F；x=+INF->0x7E；x=-INF->0x7F；x=±0->0x00/0x80
    （E4M3 编码无 INF 码，INF 特例在 FP32 标量链层钉住）；
  * 黄金向量 rtl/tb/vectors/elem_tsilu.txt（300 组，含 NaN/±0/±448/极值边角）
    全文件对拍；
  * v0.3 TSCAL 舍入澄清 FP8_RNE(FP32_RNE(T[s]×C[cs][0][0]))（双舍入）的 pin 位型。
"""
import math
import os
import struct
import sys
import unittest

import numpy as np

_SW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SW not in sys.path:
    sys.path.insert(0, _SW)

from moonarc_isa import (  # noqa: E402
    IllegalInstructionError,
    Simulator,
    decode_word,
    encode_instruction,
    silu_f32,
)
from moonarc_isa.f32math import f32_bits, f32_from_bits  # noqa: E402
from moonarc_quant import decode_e4m3, encode_e4m3  # noqa: E402

CANON_NAN = 0x7FC00000
F32_MAX = 3.4028234663852886e38
_VECTORS = os.path.join(os.path.dirname(_SW), "rtl", "tb", "vectors")


# ---------------------------------------------------------------------------
# 独立参考实现（struct 舍入；f64 中间量对 +,-,* 精确 -> 单次 C 级 f32 RNE）
# 与 sw/moonarc_isa/f32math.py 的 numpy 通路相互独立。
# ---------------------------------------------------------------------------

def f32(x):
    """FP32_RNE：f64 精确值单次舍入到 f32（C 级转换 = IEEE RNE，溢出 -> ±inf）。"""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def bits(x):
    return struct.unpack("<I", struct.pack("<f", np.float32(x)))[0]


def frombits(b):
    return struct.unpack("<f", struct.pack("<I", int(b) & 0xFFFFFFFF))[0]


def ref_expscale_bits(y, n):
    """§2.1.2 expscale：精确乘 2^n 后单次舍入；溢出饱和 ±max；NaN -> 规范 NaN。"""
    if math.isnan(y):
        return CANON_NAN
    try:
        val = math.ldexp(y, int(n))
    except OverflowError:
        val = math.inf if y > 0 or n > 0 else -math.inf
        if y == 0.0:
            val = 0.0
    if math.isnan(val):
        return CANON_NAN
    if val > F32_MAX:
        return 0x7F7FFFFF
    if val < -F32_MAX:
        return 0xFF7FFFFF
    return bits(f32(val))


def ref_norm_parts(xb):
    e = (xb >> 23) & 0xFF
    m = xb & 0x7FFFFF
    if e == 0:
        if m == 0:
            return 0, 0
        shift = 0
        while (m & 0x400000) == 0:
            m <<= 1
            shift += 1
        m = (m << 1) & 0x7FFFFF
        return -127 - shift, m
    return e - 127, m


def ref_rne_int(t):
    if math.isnan(t):
        return 0
    if math.isinf(t):
        return 2 ** 31 - 1 if t > 0 else -(2 ** 31)
    r = round(t)
    return max(-(2 ** 31), min(2 ** 31 - 1, r))


def ref_recip_bits(xb):
    """§2.1.2 recip：种子表 + 3 次 Newton（每步 FP32 RNE）。"""
    x = frombits(xb)
    if math.isnan(x):
        return CANON_NAN
    if (xb & 0x7FFFFFFF) == 0:
        return 0x7F800000 | (xb & 0x80000000)
    if (xb & 0x7F800000) == 0x7F800000:
        return 0x80000000 if xb >> 31 else 0x00000000
    seeds = (0x3F800000, 0x3F4CCCCD, 0x3F266666, 0x3F147AE1)
    E, m = ref_norm_parts(xb)
    y = frombits(ref_expscale_bits(frombits(seeds[(m >> 21) & 3]), -E))
    for _ in range(3):
        t1 = f32(x * y)
        t2 = f32(2.0 - t1)
        y = f32(y * t2)
    return bits(y)


def ref_expf_bits(xb):
    """§2.1.2 expf：range reduction + 固定 5 乘 5 加 Horner + expscale。"""
    x = frombits(xb)
    if math.isnan(x):
        return CANON_NAN
    if (xb & 0x7F800000) == 0x7F800000:
        return 0x00000000 if xb >> 31 else 0x7F800000
    ln2c = frombits(0x3F317218)
    invln2 = frombits(0x3FB8AA3B)
    coeffs = [frombits(c) for c in
              (0x3C088889, 0x3D2AAAAB, 0x3E2AAAAB, 0x3F000000, 0x3F800000)]
    t = f32(x * invln2)
    n = ref_rne_int(t)
    n = max(-2048, min(2048, n))
    p1 = f32(f32(float(n)) * ln2c)
    r = f32(x - p1)
    u = coeffs[0]
    for c in coeffs[1:]:
        u = f32(f32(u * r) + c)
    P = f32(f32(u * r) + 1.0)
    return ref_expscale_bits(P, n)


def ref_silu_f32_bits(xb):
    """§2.1.4 TSILU 逐元素 FP32 链（独立 struct 参考）：返回 y 位型（FP8_RNE 前）。

    y = FP32_RNE(x * recip(FP32_RNE(expf(FP32_RNE(-x)) + 1)))。
    """
    x = frombits(xb)
    e = frombits(ref_expf_bits(bits(f32(-x))))       # e = expf(FP32_RNE(-x))
    s = f32(e + 1.0)                                 # s = FP32_RNE(e + 1)
    q = frombits(ref_recip_bits(bits(s)))            # q = recip(s)
    y = f32(x * q)                                   # y = FP32_RNE(x x q)
    return bits(y)


def ref_tsilu(s):
    """§2.1.4 TSILU：输出 8x8 E4M3 码。"""
    out = np.zeros((8, 8), dtype=np.uint8)
    for i in range(8):
        for j in range(8):
            x = decode_e4m3(int(s[i, j]))
            y = frombits(ref_silu_f32_bits(bits(x)))
            out[i, j] = encode_e4m3(y)
    return out


# ---------------------------------------------------------------------------
# 测试工具
# ---------------------------------------------------------------------------

def make_sim(program, memory=None, xregs=None):
    img = {"program": program, "memory": memory or {}, "entry_pc": 0}
    if xregs:
        img["xregs"] = xregs
    return Simulator().load(img)


def run_tsilu(s_codes):
    sim = make_sim([{"op": "TSILU", "args": ["T1", "T0"]}])
    sim.T[0] = s_codes
    sim.run()
    return sim.T[1]


def rand_tile(rng, lo=0, hi=256):
    return rng.integers(lo, hi, (8, 8)).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. 编码（§2）：round-trip、固定位型、非法 trap
# ---------------------------------------------------------------------------

class TestEncodingV03(unittest.TestCase):
    def test_roundtrip(self):
        cases = [
            ("TSILU", ["T7", "T0"]),
            ("TSILU", ["T2", "T5"]),
            ("TSILU", ["T0", "T0"]),
            ("TSILU", ["T3", "T3"]),
        ]
        for op, args in cases:
            word = encode_instruction(op, args)
            op2, args2 = decode_word(word)
            self.assertEqual(op2, op)
            self.assertEqual(args2, args, f"{op} {args} -> {args2}")

    def test_fixed_word_bits(self):
        # 手算位型锚定：funct7=1(31:25) rs2=0 rs1=Ts funct3=111 rd=Td opcode=0x0B
        self.assertEqual(encode_instruction("TSILU", ["T2", "T5"]), 0x0202F10B)
        self.assertEqual(encode_instruction("TSILU", ["T7", "T0"]), 0x0200738B)
        self.assertEqual(encode_instruction("TSILU", ["T0", "T0"]), 0x0200700B)

    def test_rs2_ignored(self):
        # §2：TSILU 的 rs2 忽略=0（编码固定 0，解码不校验，同 TRMSNORM/TSOFTMAX）
        base = encode_instruction("TSILU", ["T2", "T5"])
        for rs2 in (0, 1, 7):
            word = (base & ~(0x1F << 20)) | (rs2 << 20)
            op, args = decode_word(word)
            self.assertEqual((op, args), ("TSILU", ["T2", "T5"]))
        self.assertEqual((base >> 20) & 0x1F, 0)  # 编码固定 0

    def test_dispatch_pair(self):
        # funct3=111：funct7=0 -> TSCAL，funct7=1 -> TSILU
        self.assertEqual(decode_word(encode_instruction("TSCAL", ["T1", "T0", "C0"]))[0],
                         "TSCAL")
        self.assertEqual(decode_word(encode_instruction("TSILU", ["T1", "T0"]))[0],
                         "TSILU")

    def test_illegal_funct7_traps(self):
        sim = make_sim([])
        for f7 in (2, 3, 4, 127):   # funct3=111 仅 funct7=0/1 合法
            word = 0x0B | (f7 << 25) | (7 << 12)
            with self.assertRaises(IllegalInstructionError):
                sim.execute_word(word)
        word = 0x0B | (3 << 25) | (6 << 12)   # funct3=110 仅 funct7=0/1/2
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)

    def test_index_out_of_range_traps(self):
        sim = make_sim([])
        # rd=Td 越界
        word = encode_instruction("TSILU", ["T2", "T5"])
        word = (word & ~(0x1F << 7)) | (8 << 7)
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)
        # rs1=Ts 越界
        word = encode_instruction("TSILU", ["T2", "T5"])
        word = (word & ~(0x1F << 15)) | (9 << 15)
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)

    def test_encode_rejects_bad_args(self):
        with self.assertRaises(ValueError):
            encode_instruction("TSILU", ["T0"])              # 参数个数
        with self.assertRaises(ValueError):
            encode_instruction("TSILU", ["T0", "T1", "T2"])   # 参数个数
        with self.assertRaises(ValueError):
            encode_instruction("TSILU", ["T8", "T0"])         # T 索引越界
        with self.assertRaises(ValueError):
            encode_instruction("TSILU", ["T0", "C1"])         # 寄存器类错误


# ---------------------------------------------------------------------------
# 2. TSILU 语义（§2.1.4）：逐 bit 对拍 + 特例 + 边角
# ---------------------------------------------------------------------------

class TestTSILU(unittest.TestCase):
    def test_all_256_codes_bit_exact(self):
        # 全 256 个 E4M3 码逐个过链，模拟器 vs 独立 struct 参考逐 bit 一致
        codes = np.arange(256, dtype=np.uint8).reshape(8, 32)
        s = np.zeros((8, 8), dtype=np.uint8)
        got = np.zeros((8, 8), dtype=np.uint8)
        want = np.zeros((8, 8), dtype=np.uint8)
        for k in range(4):
            s[:, :] = codes[:, k * 8:(k + 1) * 8]
            got[:, :] = run_tsilu(s)
            want[:, :] = ref_tsilu(s)
            np.testing.assert_array_equal(got, want, err_msg=f"sweep chunk {k}")

    def test_random_tiles_bit_exact(self):
        rng = np.random.default_rng(308)
        for _ in range(6):
            s = rand_tile(rng)          # 全码域（含 NaN 码 0x7F/0xFF）
            np.testing.assert_array_equal(run_tsilu(s), ref_tsilu(s))

    def test_special_codes_pin(self):
        # 特例与极值边角（逐码钉住）：
        #   0x7F/0xFF(NaN) -> 0x7F；0x00/0x80(±0) -> 0x00/0x80；
        #   0x7E(+448) -> 0x7E（silu(+448)≈+448）；0xFE(-448) -> 0x80（-> -0）；
        #   0x01(2^-9) -> 0x01（silu 略高于 2^-10 中点 -> 进位回 2^-9）；
        #   0x81(-2^-9) -> 0x80（|silu| 略低于 2^-10 中点 -> -0）
        s = np.zeros((8, 8), dtype=np.uint8)
        pins = [(0x7F, 0x7F), (0xFF, 0x7F), (0x00, 0x00), (0x80, 0x80),
                (0x7E, 0x7E), (0xFE, 0x80), (0x01, 0x01), (0x81, 0x80)]
        for j, (code, want) in enumerate(pins):
            s[0, j] = code
        got = run_tsilu(s)
        for j, (code, want) in enumerate(pins):
            self.assertEqual(int(got[0, j]), want,
                             f"x=0x{code:02x}: got 0x{int(got[0, j]):02x} want 0x{want:02x}")

    def test_known_values_pin(self):
        # 语义锚点（链输出 = 真实 SiLU 的 FP8_RNE，与 f64 真值对照一致）：
        #   x=1.0 -> 0x34(0.75)；x=1.125 -> 0x36；x=2.0 -> 0x3E；
        #   x=-1.0 -> 0xA9(-0.28125)；x=-2.0 -> 0xA7(-0.234375)
        s = np.zeros((8, 8), dtype=np.uint8)
        pins = [(0x38, 0x34), (0x39, 0x36), (0x40, 0x3E), (0xB8, 0xA9), (0xC0, 0xA7)]
        for j, (code, want) in enumerate(pins):
            s[0, j] = code
        got = run_tsilu(s)
        for j, (code, want) in enumerate(pins):
            self.assertEqual(int(got[0, j]), want,
                             f"x=0x{code:02x}: got 0x{int(got[0, j]):02x} want 0x{want:02x}")

    def test_scalar_specials_fp32_level(self):
        # E4M3 编码无 INF 码，±INF 特例在 FP32 标量链层钉住（§2.1.4 机械链导出）：
        #   NaN -> 0x7F；+INF -> e=0 -> q=0.5 -> y=+INF -> 0x7E；
        #   -INF -> e=+INF -> q=0 -> y=-INF x 0 = NaN -> 0x7F；±0 -> 0x00/0x80
        cases = [(0x7FC00000, 0x7F), (0x7F800000, 0x7E), (0xFF800000, 0x7F),
                 (0x00000000, 0x00), (0x80000000, 0x80)]
        for xb, want in cases:
            y = silu_f32(f32_from_bits(xb))
            got = encode_e4m3(float(y))
            self.assertEqual(got, want,
                             f"x=0x{xb:08x}: got 0x{got:02x} want 0x{want:02x}")
        # y 层位型：+INF 保持 +INF；-INF 输入产出 NaN
        self.assertEqual(f32_bits(silu_f32(f32_from_bits(0x7F800000))), 0x7F800000)
        self.assertTrue(math.isnan(float(silu_f32(f32_from_bits(0xFF800000)))))

    def test_chain_matches_true_silu(self):
        # 数学健全性：链输出 FP32 y 与 f64 真实 SiLU(x)=x/(1+exp(-x)) 相对接误差
        # 保持在紧界（定长链近似，非逐 bit 等于真值；此断言语义=实现了 SiLU 数学）
        rng = np.random.default_rng(309)
        xs = rng.uniform(-8.0, 8.0, 200)
        for v in xs:
            x = np.float32(v)
            y = float(silu_f32(x))
            true = float(x) / (1.0 + math.exp(-float(x)))
            denom = max(abs(true), 1e-6)
            self.assertLess(abs(y - true) / denom, 1e-4, f"x={float(x)}")

    def test_vector_file_all_lines(self):
        # 黄金向量 rtl/tb/vectors/elem_tsilu.txt（300 组）逐行对拍
        path = os.path.join(_VECTORS, "elem_tsilu.txt")
        if not os.path.isfile(path):
            self.skipTest("vector file elem_tsilu.txt not present")
        n = 0
        seen = set()
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                a_hex, want_hex = line.split()
                self.assertEqual(len(a_hex), 128)
                self.assertEqual(len(want_hex), 128)
                ta = np.array([int(a_hex[2 * k:2 * k + 2], 16)
                               for k in range(64)], dtype=np.uint8).reshape(8, 8)
                want = [int(want_hex[2 * k:2 * k + 2], 16) for k in range(64)]
                got = run_tsilu(ta).reshape(-1)
                self.assertEqual([int(v) for v in got], want, f"line {n}")
                seen.update(int(v) for v in ta.reshape(-1))
                n += 1
        self.assertEqual(n, 300)
        # 边角覆盖：NaN/±0/±448/最小次规格化必现于输入
        for c in (0x7F, 0xFF, 0x00, 0x80, 0x7E, 0xFE, 0x01, 0x81):
            self.assertIn(c, seen, f"corner code 0x{c:02x} missing from inputs")


# ---------------------------------------------------------------------------
# 3. TSCAL 舍入澄清（v0.3 勘误 pin：FP8_RNE(FP32_RNE(x×C)) 双舍入）
# ---------------------------------------------------------------------------

class TestTSCALRoundingClarification(unittest.TestCase):
    def test_fp32_stage_then_fp8_rounding_pin(self):
        # ISA-Moonarc-v0.3 §2.1.3：TSCAL = FP8_RNE(FP32_RNE(T[s] x C[cs][0][0]))，
        # 双舍入为唯一语义（实现不变，此处加断言钉住）：
        # xs=1.125(0x39)、c=0x3F71C71D 的精确积恰高于 E4M3 平分点 1.0625
        # 一个 5x2^-27 尾差；FP32_RNE 先行 -> 恰为平分点 -> ties-to-even -> 0x38。
        sim = make_sim([{"op": "TSCAL", "args": ["T1", "T0", "C0"]}])
        sim.T[0] = np.zeros((8, 8), dtype=np.uint8)
        sim.T[0][0, 0] = 0x39
        sim.C[0][0, 0] = np.float32(frombits(0x3F71C71D))
        sim.run()
        self.assertEqual(int(sim.T[1][0, 0]), 0x38)


if __name__ == "__main__":
    unittest.main()
