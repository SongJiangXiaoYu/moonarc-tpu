# -*- coding: utf-8 -*-
"""ISA v0.2 新增 MTX 指令单元测试：TEWMUL/TRMSNORM/TSOFTMAX/TSCAL 逐 bit 语义。

覆盖 docs/ISA-Moonarc-v0.2.md §2（编码/非法 trap）、§2.1.2（定长超越函数
expscale/recip/rsqrt/expf）、§2.1.3（四条新指令语义）。

参考实现策略（三层锚定）：
  1. 黄金向量：rtl/tb/vectors/fp32_{recip,rsqrt,exp}.txt（rtl/tools 生成、RTL 已
     逐 bit 验证的位型对）—— 硬编码关键子集 + 全文件对照（文件存在时）；
  2. 独立参考：本文件内用 struct 舍入（f64 精确中间量 + 单次 C 级 f32 舍入）
     从文档伪代码重写算法，与 moonarc_isa.f32math（numpy f32 通路）交叉对照；
  3. 特例/边界定点：NaN/±0/±INF/饱和/次规格化/舍入 ties-to-even/定长 rsqrt
     退化点等已知位型直接断言。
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
    expf,
    expscale,
    recip,
    rsqrt,
)
from moonarc_isa.f32math import f32_bits, f32_from_bits  # noqa: E402
from moonarc_quant import decode_e4m3, encode_e4m3  # noqa: E402

CANON_NAN = 0x7FC00000
F32_MAX = 3.4028234663852886e38
_VECTORS = os.path.join(os.path.dirname(_SW), "rtl", "tb", "vectors")


# ---------------------------------------------------------------------------
# 独立参考实现（struct 舍入；f64 中间量对 +,-,* 精确 -> 单次 C 级 f32 RNE）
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
    """x = 1.f x 2^E（次规格化 E = -127-shift，f = (m<<1) & 0x7FFFFF）。"""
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


def ref_rsqrt_bits(xb):
    """§2.1.2 rsqrt：y0 = 2^-floor(E/2) + 3 次 Newton（每步 FP32 RNE）。"""
    x = frombits(xb)
    if math.isnan(x):
        return CANON_NAN
    if (xb & 0x7FFFFFFF) == 0:
        return 0x7F800000
    if xb >> 31:
        return CANON_NAN
    if (xb & 0x7F800000) == 0x7F800000:
        return 0x00000000
    E, _m = ref_norm_parts(xb)
    y = frombits(ref_expscale_bits(1.0, -(E // 2)))
    for _ in range(3):
        t1 = f32(x * y)
        t2 = f32(t1 * y)
        t3 = f32(0.5 * t2)
        t4 = f32(1.5 - t3)
        y = f32(y * t4)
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
    u = coeffs[0]                      # u = c5
    for c in coeffs[1:]:               # c4, c3, c2, c1
        u = f32(f32(u * r) + c)
    P = f32(f32(u * r) + 1.0)
    return ref_expscale_bits(P, n)


# ---------------------------------------------------------------------------
# §2.1.3 指令语义独立参考（输出 8x8 E4M3 码）
# ---------------------------------------------------------------------------

def ref_tewmul(a, b):
    """T[d] = FP8_RNE(T[a] x T[b])：E4M3xE4M3 精确积 + RNE 回 E4M3。"""
    out = np.zeros((8, 8), dtype=np.uint8)
    for i in range(8):
        for j in range(8):
            xa = decode_e4m3(int(a[i, j]))
            xb = decode_e4m3(int(b[i, j]))
            out[i, j] = encode_e4m3(f32(xa * xb))
    return out


def ref_trmsnorm(s):
    """§2.1.3 TRMSNORM：逐行 m=RNE(Σ sq/8)、g=rsqrt(m)、y=RNE(x*g)。"""
    out = np.zeros((8, 8), dtype=np.uint8)
    for i in range(8):
        xs = [decode_e4m3(int(s[i, j])) for j in range(8)]
        acc = 0.0
        for j in range(8):
            sq = xs[j] * xs[j]           # 平方为精确积（8bit 尾数）
            acc = f32(acc + sq)          # j=0..7 固定顺序 RNE 加
        m = f32(acc * 0.125)             # FP32_RNE(x 0x3E800000)
        g = frombits(ref_rsqrt_bits(bits(m)))
        for j in range(8):
            y = f32(xs[j] * g)           # FP32_RNE(x x g)（0xINF -> NaN）
            out[i, j] = encode_e4m3(y)
    return out


def ref_tsoftmax(s):
    """§2.1.3 TSOFTMAX：逐行 M、e_j=expf、S 顺序 RNE 加、q=recip(S)。"""
    out = np.zeros((8, 8), dtype=np.uint8)
    for i in range(8):
        xs = [decode_e4m3(int(s[i, j])) for j in range(8)]
        if any(math.isnan(v) for v in xs):
            m = float("nan")             # NaN 视为最大
        else:
            m = max(xs)
        e = [frombits(ref_expf_bits(bits(f32(x - m)))) for x in xs]
        acc = 0.0
        for ev in e:
            acc = f32(acc + ev)          # j=0..7 固定顺序 RNE 加
        q = frombits(ref_recip_bits(bits(acc)))
        for j in range(8):
            out[i, j] = encode_e4m3(f32(e[j] * q))
    return out


def ref_tscal(s, c):
    """§2.1.3 TSCAL：T[d] = FP8_RNE(FP32_RNE(T[s] x C[cs][0][0]))。"""
    out = np.zeros((8, 8), dtype=np.uint8)
    for i in range(8):
        for j in range(8):
            xs = decode_e4m3(int(s[i, j]))
            out[i, j] = encode_e4m3(f32(xs * c))
    return out


# ---------------------------------------------------------------------------
# 测试工具
# ---------------------------------------------------------------------------

def make_sim(program, memory=None, xregs=None):
    img = {"program": program, "memory": memory or {}, "entry_pc": 0}
    if xregs:
        img["xregs"] = xregs
    return Simulator().load(img)


def rand_tile(rng, lo=0, hi=256):
    return rng.integers(lo, hi, (8, 8)).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. 黄金向量（rtl/tb/vectors，RTL 已逐 bit 验证）
# ---------------------------------------------------------------------------

RECIP_GOLDEN = [
    ("00000000", "7f800000"), ("80000000", "ff800000"),
    ("3f800000", "3f800000"), ("bf800000", "437f0000"),
    ("40000000", "3f000000"), ("3f000000", "40000000"),
    ("40800000", "3e800000"), ("3e800000", "40800000"),
    ("7f800000", "00000000"), ("ff800000", "80000000"),
    ("7fc00000", "7fc00000"), ("7f7fc99e", "002006cd"),
    ("0082ab1e", "7e7ac5ac"), ("00000001", "ff800000"),
    ("43e00000", "3b124924"), ("c3e00000", "3f1ab9ab"),
    ("3f7ffffe", "3f7ffffc"), ("3f800001", "3f7ffffe"),
    ("6a0edba0", "14e55ff1"), ("505c962c", "2e948ca2"),
    ("853bde1a", "7e29bff1"), ("03090016", "7bef2e92"),
]

RSQRT_GOLDEN = [
    ("00000000", "7f800000"), ("80000000", "7f800000"),
    ("3f800000", "3f800000"), ("bf800000", "7fc00000"),
    ("40000000", "3f318000"), ("3f000000", "3fb18000"),
    ("40800000", "3f000000"), ("3e800000", "40000000"),
    ("7f800000", "00000000"), ("ff800000", "7fc00000"),
    ("7fc00000", "7fc00000"), ("7f7fc99e", "9f800d9b"),
    ("0082ab1e", "5efd5f62"), ("00000001", "64b18000"),
    ("43e00000", "3d4100d9"), ("c3e00000", "7fc00000"),
    ("3f7ffffe", "bf800000"), ("3f800001", "3f7fffff"),
    ("6a0edba0", "2a1e6017"), ("505c962c", "b6d6bf1d"),
    ("853bde1a", "7fc00000"), ("03090016", "5da6df67"),
]

EXPF_GOLDEN = [
    ("00000000", "3f800000"), ("80000000", "3f800000"),
    ("3f800000", "402df84a"), ("bf800000", "3ebc5a9f"),
    ("3f000000", "3fd3094b"), ("bf000000", "3f1b4597"),
    ("41200000", "46ac14e6"), ("c1200000", "383e6bbf"),
    ("41a00000", "4de7583c"), ("c1a00000", "310da438"),
    ("7f800000", "7f800000"), ("ff800000", "00000000"),
    ("7fc00000", "7fc00000"), ("42b16666", "7f7a37f8"),
    ("c2b16666", "0020bd47"), ("42c80000", "7f7fffff"),
    ("c2c80000", "0000001b"), ("7f7fc99e", "7f7fffff"),
    ("ff7fc99e", "ff7fffff"), ("00000001", "3f800000"),
    ("3f317218", "40000000"), ("bf317218", "3f000000"),
    ("90bf37e9", "3f800000"), ("78f30bbc", "7f7fffff"),
    ("fa8077fc", "ff7fffff"), ("d95b64dd", "ff7fffff"),
    ("cf501c21", "ff7fffff"),
]


class TestF32MathGoldens(unittest.TestCase):
    """黄金向量逐 bit 对照（含特例与随机位型）。"""

    def _check(self, fn, table):
        for xi, yi in table:
            got = f32_bits(fn(f32_from_bits(int(xi, 16))))
            self.assertEqual(got, int(yi, 16),
                             f"x=0x{xi}: got 0x{got:08x} want 0x{yi}")

    def test_recip_golden(self):
        self._check(recip, RECIP_GOLDEN)

    def test_rsqrt_golden(self):
        self._check(rsqrt, RSQRT_GOLDEN)

    def test_expf_golden(self):
        self._check(expf, EXPF_GOLDEN)

    def test_independent_reference_matches_goldens(self):
        for xi, yi in RECIP_GOLDEN:
            self.assertEqual(ref_recip_bits(int(xi, 16)), int(yi, 16))
        for xi, yi in RSQRT_GOLDEN:
            self.assertEqual(ref_rsqrt_bits(int(xi, 16)), int(yi, 16))
        for xi, yi in EXPF_GOLDEN:
            self.assertEqual(ref_expf_bits(int(xi, 16)), int(yi, 16))

    def _full_vector_file(self, fname, fn):
        path = os.path.join(_VECTORS, fname)
        if not os.path.isfile(path):
            self.skipTest(f"vector file {fname} not present")
        n = 0
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                xi, yi = line.split()
                got = f32_bits(fn(f32_from_bits(int(xi, 16))))
                self.assertEqual(got, int(yi, 16),
                                 f"{fname} x=0x{xi}: got 0x{got:08x} want 0x{yi}")
                n += 1
        self.assertGreater(n, 1000)

    def test_full_recip_vector_file(self):
        self._full_vector_file("fp32_recip.txt", recip)

    def test_full_rsqrt_vector_file(self):
        self._full_vector_file("fp32_rsqrt.txt", rsqrt)

    def test_full_expf_vector_file(self):
        self._full_vector_file("fp32_exp.txt", expf)


class TestF32MathSpecCases(unittest.TestCase):
    """§2.1.2 特例与边界定点。"""

    def test_recip_specials(self):
        self.assertEqual(f32_bits(recip(np.float32(0.0))), 0x7F800000)
        self.assertEqual(f32_bits(recip(np.float32(-0.0))), 0xFF800000)
        self.assertEqual(f32_bits(recip(np.float32(float("inf")))), 0x00000000)
        self.assertEqual(f32_bits(recip(np.float32(float("-inf")))), 0x80000000)
        self.assertEqual(f32_bits(recip(np.float32(float("nan")))), CANON_NAN)

    def test_rsqrt_specials(self):
        self.assertEqual(f32_bits(rsqrt(np.float32(0.0))), 0x7F800000)
        self.assertEqual(f32_bits(rsqrt(np.float32(-0.0))), 0x7F800000)  # x=0 -> +INF
        self.assertEqual(f32_bits(rsqrt(np.float32(-1.0))), CANON_NAN)   # x<0
        self.assertEqual(f32_bits(rsqrt(np.float32(float("-inf")))), CANON_NAN)
        self.assertEqual(f32_bits(rsqrt(np.float32(float("inf")))), 0x00000000)
        self.assertEqual(f32_bits(rsqrt(np.float32(float("nan")))), CANON_NAN)

    def test_expf_specials(self):
        self.assertEqual(f32_bits(expf(np.float32(0.0))), 0x3F800000)
        self.assertEqual(f32_bits(expf(np.float32(-0.0))), 0x3F800000)
        self.assertEqual(f32_bits(expf(np.float32(float("inf")))), 0x7F800000)
        self.assertEqual(f32_bits(expf(np.float32(float("-inf")))), 0x00000000)
        self.assertEqual(f32_bits(expf(np.float32(float("nan")))), CANON_NAN)
        # 常数：expf(ln2c) = 2.0，expf(-ln2c) = 0.5（黄金向量已含，此处显式锚定）
        self.assertEqual(f32_bits(expf(np.float32(frombits(0x3F317218)))), 0x40000000)
        self.assertEqual(f32_bits(expf(np.float32(frombits(0xBF317218)))), 0x3F000000)

    def test_expscale_saturation_and_underflow(self):
        # 上溢饱和 ±max（不产生 inf）
        self.assertEqual(f32_bits(expscale(np.float32(1.0), 128)), 0x7F7FFFFF)
        self.assertEqual(f32_bits(expscale(np.float32(-1.0), 128)), 0xFF7FFFFF)
        # 正常域内精确
        self.assertEqual(f32_bits(expscale(np.float32(1.0), 127)), 0x7F000000)
        # 下溢：2^-150 为 0 与 2^-149 的中点，RNE ties-to-even -> 0；
        # 1.5x2^-150 在中点之上 -> 2^-149（0x01）；0.5x2^-150 在中点之下 -> 0
        self.assertEqual(f32_bits(expscale(np.float32(1.0), -150)), 0x00000000)
        self.assertEqual(f32_bits(expscale(np.float32(2.0), -150)), 0x00000001)
        self.assertEqual(f32_bits(expscale(np.float32(1.5), -150)), 0x00000001)
        self.assertEqual(f32_bits(expscale(np.float32(0.5), -150)), 0x00000000)
        # NaN -> 规范 NaN；±0 x 2^n = ±0
        self.assertEqual(f32_bits(expscale(np.float32(float("nan")), 3)), CANON_NAN)
        self.assertEqual(f32_bits(expscale(np.float32(0.0), 5)), 0x00000000)
        self.assertEqual(f32_bits(expscale(np.float32(-0.0), 5)), 0x80000000)

    def test_rsqrt_degenerate_fixed_point(self):
        # §2.1.2 定长 rsqrt：x=1.5x2^E（E 奇）-> q=floor(E/2)，z0 = x*y0^2 = 3
        # -> 迭代 1 步落入 y=0 不动点 -> 输出 0。文档定长算法的确定性行为。
        self.assertEqual(f32_bits(rsqrt(np.float32(3.0))), 0x00000000)    # 1.5x2^1
        self.assertEqual(f32_bits(rsqrt(np.float32(0.75))), 0x00000000)   # 1.5x2^-1

    def test_subnormal_normalization_reference(self):
        # 次规格化 1.f 归一化（E = -127-shift, f = (m<<1) & 0x7FFFFF）
        # recip(2^-149)：黄金向量位型（定长迭代在该极值的确定性输出）
        self.assertEqual(f32_bits(recip(np.float32(frombits(0x00000001)))), 0xFF800000)
        self.assertEqual(f32_bits(rsqrt(np.float32(frombits(0x00000001)))), 0x64B18000)

    def test_struct_reference_cross_check_random(self):
        # numpy f32 通路（f32math）vs struct 舍入独立参考：随机位型逐 bit 一致
        rng = np.random.default_rng(20261207)
        for xb in rng.integers(0, 2 ** 32, 300, dtype=np.uint64).astype(np.uint32):
            xb = int(xb)
            x = f32_from_bits(xb)
            self.assertEqual(f32_bits(recip(x)), ref_recip_bits(xb), f"recip 0x{xb:08x}")
            self.assertEqual(f32_bits(rsqrt(x)), ref_rsqrt_bits(xb), f"rsqrt 0x{xb:08x}")
            self.assertEqual(f32_bits(expf(x)), ref_expf_bits(xb), f"expf 0x{xb:08x}")


# ---------------------------------------------------------------------------
# 2. 编码（§2）：round-trip、固定位型、非法 trap
# ---------------------------------------------------------------------------

class TestEncodingV02(unittest.TestCase):
    def test_roundtrip_all_four(self):
        cases = [
            ("TEWMUL", ["T3", "T1", "T7"]),
            ("TEWMUL", ["T0", "T0", "T0"]),
            ("TRMSNORM", ["T2", "T5"]),
            ("TSOFTMAX", ["T7", "T0"]),
            ("TSCAL", ["T1", "T6", "C2"]),
            ("TSCAL", ["T0", "T0", "C0"]),
        ]
        for op, args in cases:
            word = encode_instruction(op, args)
            op2, args2 = decode_word(word)
            self.assertEqual(op2, op)
            self.assertEqual(args2, args, f"{op} {args} -> {args2}")

    def test_fixed_word_bits(self):
        # 手算位型锚定编码布局（funct7/funct3/rd/rs1/rs2/opcode）
        self.assertEqual(encode_instruction("TEWMUL", ["T3", "T1", "T7"]), 0x0070E18B)
        self.assertEqual(encode_instruction("TRMSNORM", ["T2", "T5"]), 0x0202E10B)
        self.assertEqual(encode_instruction("TSOFTMAX", ["T2", "T5"]), 0x0402E10B)
        self.assertEqual(encode_instruction("TSCAL", ["T1", "T6", "C2"]), 0x0023708B)

    def test_trmsnorm_tsoftmax_rs2_ignored(self):
        # §2：TRMSNORM/TSOFTMAX 的 rs2 忽略（编码固定 0，解码不校验）
        base = encode_instruction("TRMSNORM", ["T2", "T5"])
        for rs2 in (0, 1, 7):
            word = (base & ~(0x1F << 20)) | (rs2 << 20)
            op, args = decode_word(word)
            self.assertEqual((op, args), ("TRMSNORM", ["T2", "T5"]))

    def test_illegal_funct7_traps(self):
        sim = make_sim([])
        for f3 in (6, 7):
            for f7 in (3, 4, 127):
                word = 0x0B | (f7 << 25) | (f3 << 12)
                with self.assertRaises(IllegalInstructionError):
                    sim.execute_word(word)
        for f7 in (2, 3, 4):  # TSCAL 仅 funct7=0（v0.3 起 funct7=1 = TSILU，合法）
            word = 0x0B | (f7 << 25) | (7 << 12)
            with self.assertRaises(IllegalInstructionError):
                sim.execute_word(word)

    def test_index_out_of_range_traps(self):
        sim = make_sim([])
        # TSCAL Cs 越界
        word = encode_instruction("TSCAL", ["T1", "T0", "C3"])
        word = (word & ~(0x1F << 20)) | (4 << 20)
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)
        # TEWMUL T 索引越界
        word = encode_instruction("TEWMUL", ["T3", "T1", "T7"])
        word = (word & ~(0x1F << 7)) | (8 << 7)
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)
        # TRMSNORM T 索引越界
        word = encode_instruction("TRMSNORM", ["T2", "T5"])
        word = (word & ~(0x1F << 15)) | (9 << 15)
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)

    def test_encode_rejects_bad_args(self):
        with self.assertRaises(ValueError):
            encode_instruction("TSCAL", ["T0", "T0", "C4"])
        with self.assertRaises(ValueError):
            encode_instruction("TEWMUL", ["T8", "T0", "T0"])
        with self.assertRaises(ValueError):
            encode_instruction("TRMSNORM", ["T0"])
        with self.assertRaises(ValueError):
            encode_instruction("TSOFTMAX", ["T0", "T1", "T2"])

    def test_program_json_path_roundtrip(self):
        sim = make_sim([{"op": "TEWMUL", "args": ["T2", "T0", "T1"]}])
        sim.T[0][:] = 0x38  # 1.0
        sim.T[1][:] = 0x40  # 2.0
        sim.run()
        self.assertTrue(np.all(sim.T[2] == 0x40))  # 1.0 x 2.0 = 2.0 -> 0x40


# ---------------------------------------------------------------------------
# 3. TEWMUL（§2.1.3）
# ---------------------------------------------------------------------------

class TestTEWMUL(unittest.TestCase):
    def test_random_tiles_bit_exact(self):
        rng = np.random.default_rng(301)
        for _ in range(6):
            a = rand_tile(rng)
            b = rand_tile(rng)
            sim = make_sim([{"op": "TEWMUL", "args": ["T2", "T0", "T1"]}])
            sim.T[0], sim.T[1] = a, b
            sim.run()
            np.testing.assert_array_equal(sim.T[2], ref_tewmul(a, b))

    def test_exact_product_and_rne(self):
        # 真平分点：0x3C(1.5) x 0x3D(1.75) = 2.625 = E4M3 2.5(0x42)/2.75(0x43)
        # 中点 -> RNE ties-to-even -> 2.5(0x42)（精确积 8bit 尾数，直接定 E4M3）
        sim = make_sim([{"op": "TEWMUL", "args": ["T2", "T0", "T1"]}])
        sim.T[0][:] = 0x3C
        sim.T[1][:] = 0x3D
        sim.run()
        self.assertEqual(int(sim.T[2][0, 0]), 0x42)

    def test_saturation_nan_zero(self):
        sim = make_sim([{"op": "TEWMUL", "args": ["T2", "T0", "T1"]}])
        a = np.zeros((8, 8), dtype=np.uint8)
        b = np.zeros((8, 8), dtype=np.uint8)
        a[0, 0], b[0, 0] = 0x7E, 0x40   # 448 x 2 = 896 -> 饱和 0x7E
        a[0, 1], b[0, 1] = 0xFE, 0x40   # -448 x 2 -> 0xFE
        a[0, 2], b[0, 2] = 0x7F, 0x38   # NaN -> 0x7F
        a[0, 3], b[0, 3] = 0x38, 0xFF   # x (-NaN) -> 0x7F
        a[0, 4], b[0, 4] = 0x00, 0x80   # +0 x -0 = -0 -> 0x80
        a[0, 5], b[0, 5] = 0x01, 0x01   # 2^-9 x 2^-9 = 2^-18 -> 0（低于半网格）
        sim.T[0], sim.T[1] = a, b
        sim.run()
        got = [int(sim.T[2][0, j]) for j in range(8)]
        self.assertEqual(got[:6], [0x7E, 0xFE, 0x7F, 0x7F, 0x80, 0x00])


# ---------------------------------------------------------------------------
# 4. TRMSNORM（§2.1.3）
# ---------------------------------------------------------------------------

class TestTRMSNORM(unittest.TestCase):
    def test_random_tiles_bit_exact(self):
        rng = np.random.default_rng(302)
        for _ in range(6):
            s = rand_tile(rng, 0, 127)  # 无 NaN 码
            sim = make_sim([{"op": "TRMSNORM", "args": ["T1", "T0"]}])
            sim.T[0] = s
            sim.run()
            np.testing.assert_array_equal(sim.T[1], ref_trmsnorm(s))

    def test_zero_row_outputs_nan_row(self):
        # §2.1.3：m=0 -> g=rsqrt(0)=+INF，0xINF -> 0x7F -> 输出 0x7F 行
        s = np.zeros((8, 8), dtype=np.uint8)
        sim = make_sim([{"op": "TRMSNORM", "args": ["T1", "T0"]}])
        sim.T[0] = s
        sim.run()
        self.assertTrue(np.all(sim.T[1] == 0x7F))

    def test_known_row_values(self):
        # 行 [1.0, 0 x7]：m = RNE(1/8)=0.125 -> g=rsqrt(0.125)=0x40318000
        # y0 = 1.0 x g = 2.7734375 -> FP8_RNE = 2.75(0x43)；其余 0 x g = 0 -> 0x00
        s = np.zeros((8, 8), dtype=np.uint8)
        s[0, 0] = 0x38
        sim = make_sim([{"op": "TRMSNORM", "args": ["T1", "T0"]}])
        sim.T[0] = s
        sim.run()
        self.assertEqual(int(sim.T[1][0, 0]), 0x43)
        self.assertEqual([int(sim.T[1][0, j]) for j in range(1, 8)], [0x00] * 7)

    def test_degenerate_rsqrt_row(self):
        # 行 [2.0 x6, 0 x2]：m = 24/8 = 3.0 -> 定长 rsqrt 退化点 -> g=0
        # -> 输出行全 0x00（文档定长算法的确定性行为，逐位遵循）
        s = np.zeros((8, 8), dtype=np.uint8)
        s[0, :6] = 0x40
        sim = make_sim([{"op": "TRMSNORM", "args": ["T1", "T0"]}])
        sim.T[0] = s
        sim.run()
        self.assertEqual([int(sim.T[1][0, j]) for j in range(8)], [0x00] * 8)

    def test_nan_row_outputs_nan_row(self):
        s = np.full((8, 8), 0x38, dtype=np.uint8)
        s[0, 3] = 0x7F
        sim = make_sim([{"op": "TRMSNORM", "args": ["T1", "T0"]}])
        sim.T[0] = s
        sim.run()
        self.assertEqual([int(sim.T[1][0, j]) for j in range(8)], [0x7F] * 8)


# ---------------------------------------------------------------------------
# 5. TSOFTMAX（§2.1.3）
# ---------------------------------------------------------------------------

class TestTSOFTMAX(unittest.TestCase):
    def test_random_tiles_bit_exact(self):
        rng = np.random.default_rng(303)
        for _ in range(6):
            s = rand_tile(rng, 0, 127)
            sim = make_sim([{"op": "TSOFTMAX", "args": ["T1", "T0"]}])
            sim.T[0] = s
            sim.run()
            np.testing.assert_array_equal(sim.T[1], ref_tsoftmax(s))

    def test_uniform_row(self):
        # 行全 1.0：M=1 -> e_j=1 -> S=8 -> q=1/8 -> 输出全 0.125(0x20)
        s = np.full((8, 8), 0x38, dtype=np.uint8)
        sim = make_sim([{"op": "TSOFTMAX", "args": ["T1", "T0"]}])
        sim.T[0] = s
        sim.run()
        self.assertTrue(np.all(sim.T[1] == 0x20))

    def test_masked_row(self):
        # 行 [1.0, -448 x7]：M=1 -> e = [1, 0..]（expf 下溢）-> S=1 -> q=1
        # -> [0x38, 0x00 x7]
        s = np.zeros((8, 8), dtype=np.uint8)
        s[0, 0] = 0x38
        s[0, 1:] = 0xFE
        sim = make_sim([{"op": "TSOFTMAX", "args": ["T1", "T0"]}])
        sim.T[0] = s
        sim.run()
        self.assertEqual([int(sim.T[1][0, j]) for j in range(8)], [0x38] + [0x00] * 7)

    def test_nan_row_all_nan(self):
        # §2.1.3：NaN 视为最大 -> 输出行全 0x7F
        s = np.full((8, 8), 0x38, dtype=np.uint8)
        s[0, 5] = 0x7F
        sim = make_sim([{"op": "TSOFTMAX", "args": ["T1", "T0"]}])
        sim.T[0] = s
        sim.run()
        self.assertEqual([int(sim.T[1][0, j]) for j in range(8)], [0x7F] * 8)


# ---------------------------------------------------------------------------
# 6. TSCAL（§2.1.3）
# ---------------------------------------------------------------------------

class TestTSCAL(unittest.TestCase):
    def _run(self, s_codes, c_value, cs=0):
        sim = make_sim([{"op": "TSCAL", "args": ["T1", "T0", f"C{cs}"]}])
        sim.T[0] = s_codes
        sim.C[cs][0, 0] = np.float32(c_value)
        sim.run()
        return sim.T[1]

    def test_random_tiles_bit_exact(self):
        rng = np.random.default_rng(304)
        for _ in range(6):
            s = rand_tile(rng, 0, 256)
            c = np.float32(frombits(int(rng.integers(0, 2 ** 32))))
            if math.isnan(float(c)) or math.isinf(float(c)):
                c = np.float32(1.5)
            got = self._run(s, float(c))
            np.testing.assert_array_equal(got, ref_tscal(s, float(c)))

    def test_basic_and_saturation(self):
        s = np.zeros((8, 8), dtype=np.uint8)
        s[0, 0] = 0x38   # 1.0 x 1.5 = 1.5 -> 0x3C
        s[0, 1] = 0x7E   # 448 x 1.5 = 672 -> 饱和 0x7E
        s[0, 2] = 0x38   # 1.0 x 0 = 0 -> 0x00
        s[0, 3] = 0x7F   # NaN x c -> 0x7F
        got = self._run(s, 1.5)
        self.assertEqual(int(got[0, 0]), 0x3C)
        self.assertEqual(int(got[0, 1]), 0x7E)
        got = self._run(s, 0.0)
        self.assertEqual(int(got[0, 2]), 0x00)
        got = self._run(s, float("nan"))
        self.assertEqual(int(got[0, 3]), 0x7F)

    def test_c_group_selected_by_rs2(self):
        s = np.full((8, 8), 0x38, dtype=np.uint8)
        for cs, expect in ((0, 0x38), (3, 0x39)):   # C0=1.0 -> 1.0; C3=1.125 -> 1.125
            got = self._run(s, 1.0 if cs == 0 else 1.125, cs=cs)
            self.assertTrue(np.all(got == expect), f"C{cs}")

    def test_rne_tie_to_even_from_fp32_product(self):
        # 0x3C(1.5) x 1.75 = 2.625：E4M3 2.5(0x42)/2.75(0x43) 平分点
        # -> RNE ties-to-even -> 2.5(0x42)
        s = np.zeros((8, 8), dtype=np.uint8)
        s[0, 0] = 0x3C
        got = self._run(s, 1.75)
        self.assertEqual(int(got[0, 0]), 0x42)

    def test_fp32_stage_then_fp8_rounding_pin(self):
        # §2.1.3 TSCAL = FP8_RNE(FP32_RNE(T[s] x C[cs][0][0]))：
        # xs=1.125(0x39)、c=15845149x2^-24(0x3F71C71D) 的精确积恰高于
        # E4M3 平分点 1.0625 一个 5x2^-27 尾差。先 FP32_RNE -> 恰为平分点
        # -> E4M3 ties-to-even -> 1.0(0x38)。若从精确积直接舍入则为 0x39；
        # 本 pin 锁定 FP32_RNE 先行的读法。
        s = np.zeros((8, 8), dtype=np.uint8)
        s[0, 0] = 0x39
        got = self._run(s, frombits(0x3F71C71D))
        self.assertEqual(int(got[0, 0]), 0x38)


# ---------------------------------------------------------------------------
# 7. 编译器 v0.2 降级（moonarc_compiler）
# ---------------------------------------------------------------------------

from moonarc_compiler import CompileError, compile_graph  # noqa: E402


class TestCompilerV02(unittest.TestCase):
    def test_ewmul_lowers_to_tewmul(self):
        rng = np.random.default_rng(305)
        a = rng.uniform(-2, 2, (8, 8))
        b = rng.uniform(-2, 2, (8, 8))
        image = compile_graph(
            [{"op": "ewmul", "inputs": ["A", "B"], "output": "Y"}],
            {"A": a, "B": b})
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops, ["TLOAD", "TLOAD", "TEWMUL", "TSTORE"])
        sim = Simulator().load(image)
        sim.run()
        aq = np.array([[encode_e4m3(float(v)) for v in row] for row in a], dtype=np.uint8)
        bq = np.array([[encode_e4m3(float(v)) for v in row] for row in b], dtype=np.uint8)
        expect = ref_tewmul(aq, bq)
        raw = sim.memory.read(image["addresses"]["Y"], 64)
        np.testing.assert_array_equal(np.frombuffer(raw, dtype=np.uint8).reshape(8, 8),
                                      expect)

    def test_scale_lowers_to_tscal(self):
        rng = np.random.default_rng(306)
        a = rng.uniform(-2, 2, (8, 8))
        image = compile_graph(
            [{"op": "scale", "inputs": ["A"], "output": "Y", "scalar": 1.5}],
            {"A": a})
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops, ["TZERO", "TLOAD", "TLOAD", "TMMACC",
                               "TLOAD", "TSCAL", "TSTORE"])
        sim = Simulator().load(image)
        sim.run()
        aq = np.array([[encode_e4m3(float(v)) for v in row] for row in a], dtype=np.uint8)
        expect = ref_tscal(aq, 1.5)   # 1.5 为 E4M3 精确值，无标量量化误差
        raw = sim.memory.read(image["addresses"]["Y"], 64)
        np.testing.assert_array_equal(np.frombuffer(raw, dtype=np.uint8).reshape(8, 8),
                                      expect)

    def test_scale_scalar_quantized_to_e4m3(self):
        # ISA 无 FP32 装载：标量经 E4M3 输入量化进 C0[0][0]，口径与图输入一致
        scalar = 1.0 / 3.0
        s_q = decode_e4m3(encode_e4m3(scalar))
        a = np.full((8, 8), 1.0)
        image = compile_graph(
            [{"op": "scale", "inputs": ["A"], "output": "Y", "scalar": scalar}],
            {"A": a})
        sim = Simulator().load(image)
        sim.run()
        expect = ref_tscal(np.full((8, 8), 0x38, dtype=np.uint8), s_q)
        raw = sim.memory.read(image["addresses"]["Y"], 64)
        np.testing.assert_array_equal(np.frombuffer(raw, dtype=np.uint8).reshape(8, 8),
                                      expect)

    def test_hw_norms_lowers_to_hardware_instructions(self):
        rng = np.random.default_rng(307)
        x = rng.uniform(0.25, 4.0, (8, 8))
        for node_op, hw_op in (("rmsnorm", "TRMSNORM"), ("softmax", "TSOFTMAX")):
            image = compile_graph(
                [{"op": node_op, "inputs": ["X"], "output": "Y"}],
                {"X": x}, hw_norms=True)
            ops = [ins["op"] for ins in image["program"]]
            self.assertEqual(ops, ["TLOAD", hw_op, "TSTORE"])
            sim = Simulator().load(image)
            sim.run()
            xq = np.array([[encode_e4m3(float(v)) for v in row] for row in x], dtype=np.uint8)
            expect = ref_trmsnorm(xq) if node_op == "rmsnorm" else ref_tsoftmax(xq)
            raw = sim.memory.read(image["addresses"]["Y"], 64)
            np.testing.assert_array_equal(
                np.frombuffer(raw, dtype=np.uint8).reshape(8, 8), expect)

    def test_default_norms_still_builtin(self):
        # v0.1 兼容路径零变更：默认 rmsnorm/softmax 仍发 BUILTIN 伪指令
        x = np.zeros((8, 8))
        for node_op in ("rmsnorm", "softmax"):
            image = compile_graph(
                [{"op": node_op, "inputs": ["X"], "output": "Y"}], {"X": x})
            ops = [ins["op"] for ins in image["program"]]
            self.assertEqual(ops, ["TLOAD", "BUILTIN", "TSTORE"])

    def test_scale_rejects_bad_scalar_and_reserved_names(self):
        a = np.zeros((8, 8))
        with self.assertRaises(CompileError):
            compile_graph([{"op": "scale", "inputs": ["A"], "output": "Y"}], {"A": a})
        with self.assertRaises(CompileError):
            compile_graph([{"op": "scale", "inputs": ["A"], "output": "Y",
                            "scalar": "x"}], {"A": a})
        with self.assertRaises(CompileError):
            compile_graph([], {"#scl1": a})


if __name__ == "__main__":
    unittest.main()
