# -*- coding: utf-8 -*-
"""ISA v0.2 §2.1.2 FP32 定长超越函数（bit-exact 权威实现）。

expscale / recip / rsqrt / expf 严格按 docs/ISA-Moonarc-v0.2.md §2.1.2 的定长
算法实现：所有常数为 FP32 hex 位型，每个算术步骤单次 FP32 RNE（numpy float32
运算即 IEEE RNE）。与 rtl/tools/gen_iter_vectors.py、rtl/tools/gen_exp_vectors.py
的参考实现逐 bit 一致（黄金向量 rtl/tb/vectors/fp32_{recip,rsqrt,exp}.txt
已由 RTL 侧验证）。

要点（裁决细节）：
  * 次规格化输入归一化为 1.f 形式：E = -127 - shift，f = (m<<1) & 0x7FFFFF
    （recip 种子索引 i 取归一化尾数高 2 位）。
  * expscale：math.ldexp 精确缩放 + 单次舍入；上溢饱和 ±max(0x7F7FFFFF)、
    下溢清零（保留符号）；NaN -> 0x7FC00000；±0 x 2^n = ±0。
  * expf 的 n = RNE_int(FP32_RNE(x*invln2)) 钳位到 [-2048, 2048]（文档约定）。
  * 特例：recip(±0)=±INF、recip(±INF)=±0、rsqrt(±0)=+INF、rsqrt(x<0)=NaN、
    rsqrt(+INF)=+0、expf(-INF)=0、expf(+INF)=+INF，NaN 一律 -> 0x7FC00000。
"""
import math
import struct

import numpy as np

F = np.float32

# FP32 特殊位型
CANON_NAN = 0x7FC00000
F32_POS_INF = 0x7F800000
F32_NEG_INF = 0xFF800000
F32_POS_MAX = 0x7F7FFFFF
F32_NEG_MAX = 0xFF7FFFFF
F32_MAX = 3.4028234663852886e38  # 0x7F7FFFFF 的十进制值

N_CLAMP = 2048  # expf 步骤 1 的 n 钳位约定（§2.1.2）

# recip 种子表 c[i]（i = 归一化尾数高 2 位）
RECIP_SEEDS = (0x3F800000, 0x3F4CCCCD, 0x3F266666, 0x3F147AE1)

# expf 常数
LN2C = 0x3F317218     # ≈ ln2
INVLN2 = 0x3FB8AA3B   # ≈ 1/ln2
# Horner 系数 c5..c1（固定 5 乘 5 加顺序）
EXPF_COEFFS = (0x3C088889, 0x3D2AAAAB, 0x3E2AAAAB, 0x3F000000, 0x3F800000)

ONE = F(1.0)      # 0x3F800000
TWO = F(2.0)      # 0x40000000
HALF = F(0.5)     # 0x3F000000
ONEHALF = F(1.5)  # 0x3FC00000


def f32_bits(x) -> int:
    """FP32 值 -> 32bit 位型。"""
    return struct.unpack("<I", struct.pack("<f", np.float32(x)))[0]


def f32_from_bits(b):
    """32bit 位型 -> FP32 值。"""
    return np.float32(struct.unpack("<f", struct.pack("<I", int(b) & 0xFFFFFFFF))[0])


def expscale(y, n):
    """缩放 expscale(y, n) = FP32_RNE(y x 2^n)（§2.1.2）。

    「指数域加 n 后规格化 + RNE」：ldexp 精确缩放后单次舍入（含下溢到次规格化
    的 RNE）；上溢饱和 ±max（0x7F7FFFFF / 0xFF7FFFFF）、下溢清零（保留符号）；
    NaN -> 0x7FC00000；±0 -> ±0。与 gen_exp_vectors.scale_exact 逐 bit 一致
    （含其 OverflowError 收尾分支；该分支在本规范任何调用路径下符号均正确）。
    """
    y = F(y)
    if np.isnan(y):
        return f32_from_bits(CANON_NAN)
    fy = float(y)
    try:
        val = math.ldexp(fy, int(n))
    except OverflowError:
        # 仅 |y x 2^n| 超出 f64 域时进入；按参考实现收尾（y>0 或 n>0 -> +inf）
        val = math.inf if fy > 0 or n > 0 else -math.inf
        if fy == 0.0:
            val = 0.0
    if math.isnan(val):
        return f32_from_bits(CANON_NAN)
    if val > F32_MAX:
        return f32_from_bits(F32_POS_MAX)
    if val < -F32_MAX:
        return f32_from_bits(F32_NEG_MAX)
    return F(val)


def _norm_parts(x):
    """x = 1.f x 2^E（次规格化先规格化）-> (E, f)。

    次规格化：E = -127 - shift，f = (m<<1) & 0x7FFFFF（shift = 左移使 m 置于
    0x400000 的次数）。与 gen_iter_vectors._norm_parts 一致。
    """
    b = f32_bits(x)
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    if e == 0:
        if m == 0:
            return 0, 0
        shift = 0
        while (m & 0x400000) == 0:
            m <<= 1
            shift += 1
        m = (m << 1) & 0x7FFFFF
        E = -127 - shift
    else:
        E = e - 127
    return E, m


def rne_int(v):
    """FP32 -> int 就近取整 ties-to-even（§2.1.2 expf 步骤 1/2）。

    非有限值按符号钳位到 int32 域（与 gen_exp_vectors.rne_int 一致）。
    """
    f = float(v)
    if math.isnan(f):
        return 0
    if math.isinf(f):
        return 2 ** 31 - 1 if f > 0 else -(2 ** 31)
    r = round(f)  # Python round = ties-to-even
    if r > 2 ** 31 - 1:
        r = 2 ** 31 - 1
    if r < -(2 ** 31):
        r = -(2 ** 31)
    return r


def recip(x):
    """recip(x)（§2.1.2）：种子表 + 3 次 Newton 迭代，输出 y3。

    迭代：y := FP32_RNE(y x FP32_RNE(2.0 - FP32_RNE(x x y)))。
    特例：x=0 -> ±INF（按符号）；x=±INF -> ±0；NaN -> 0x7FC00000。
    """
    x = F(x)
    if np.isnan(x):
        return f32_from_bits(CANON_NAN)
    b = f32_bits(x)
    if (b & 0x7FFFFFFF) == 0:                 # ±0
        return f32_from_bits(F32_POS_INF | (b & 0x80000000))
    if (b & 0x7F800000) == 0x7F800000:        # ±INF
        return F(-0.0) if (b >> 31) else F(0.0)
    E, m = _norm_parts(x)
    i = (m >> 21) & 0x3                       # 归一化尾数高 2 位
    y = expscale(f32_from_bits(RECIP_SEEDS[i]), -E)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(3):
            t1 = F(x * y)                     # FP32_RNE(x x y)
            t2 = F(TWO - t1)                  # FP32_RNE(2.0 - t1)
            y = F(y * t2)                     # FP32_RNE(y x t2)
    return y


def rsqrt(x):
    """rsqrt(x)（§2.1.2）：y0 = expscale(1.0, -floor(E/2)) + 3 次 Newton，输出 y3。

    迭代：y := FP32_RNE(y x FP32_RNE(1.5 - FP32_RNE(0.5 x FP32_RNE(x x y x y))))，
    每步单次 RNE（x x y x y 按左结合逐乘 RNE）。
    特例：x=0 -> +INF；x<0 -> 0x7FC00000；NaN -> 0x7FC00000；+INF -> +0。
    """
    x = F(x)
    if np.isnan(x):
        return f32_from_bits(CANON_NAN)
    b = f32_bits(x)
    if (b & 0x7FFFFFFF) == 0:                 # ±0 -> +INF
        return f32_from_bits(F32_POS_INF)
    if b >> 31:                               # x < 0（含 -INF）-> NaN
        return f32_from_bits(CANON_NAN)
    if (b & 0x7F800000) == 0x7F800000:        # +INF -> +0
        return F(0.0)
    E, _m = _norm_parts(x)
    q = E // 2                                # floor(E/2)
    y = expscale(ONE, -q)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(3):
            t1 = F(x * y)                     # FP32_RNE(x x y)
            t2 = F(t1 * y)                    # FP32_RNE(t1 x y)
            t3 = F(HALF * t2)                 # FP32_RNE(0.5 x t2)
            t4 = F(ONEHALF - t3)              # FP32_RNE(1.5 - t3)
            y = F(y * t4)                     # FP32_RNE(y x t4)
    return y


def expf(x):
    """expf(x)（§2.1.2）：range reduction + 固定 Horner + expscale。

    1. n = RNE_int(FP32_RNE(x x invln2))，钳位 [-2048, 2048]；
    2. r = FP32_RNE(x - FP32_RNE(FP32_RNE(n) x ln2c))；
    3. u = c5; u=RNE(u x r + c4); u=RNE(u x r + c3); u=RNE(u x r + c2);
       u=RNE(u x r + c1); P=RNE(u x r + 1)（固定 5 乘 5 加，每步 FP32 RNE）；
    4. y = expscale(P, n)。
    特例：x=-INF -> 0；x=+INF -> +INF；NaN -> 0x7FC00000；上溢按 expscale 饱和。
    """
    x = F(x)
    if np.isnan(x):
        return f32_from_bits(CANON_NAN)
    b = f32_bits(x)
    if (b & 0x7F800000) == 0x7F800000:
        return F(0.0) if (b >> 31) else f32_from_bits(F32_POS_INF)
    with np.errstate(over="ignore", invalid="ignore"):
        t = F(x * f32_from_bits(INVLN2))      # FP32_RNE(x x invln2)
        n = rne_int(t)
        if n > N_CLAMP:
            n = N_CLAMP
        if n < -N_CLAMP:
            n = -N_CLAMP
        nf = F(n)                             # RNE_int 的 n 先转回 FP32
        p1 = F(nf * f32_from_bits(LN2C))      # FP32_RNE(n x ln2c)
        r = F(x - p1)                         # FP32_RNE(x - p1)
        u = f32_from_bits(EXPF_COEFFS[0])     # u = c5
        for c in EXPF_COEFFS[1:]:             # c4, c3, c2, c1
            u = F(F(u * r) + f32_from_bits(c))
        P = F(F(u * r) + ONE)                 # P = u x r + 1
    return expscale(P, n)

def silu_f32(x):
    """TSILU 逐元素 FP32 链（ISA v0.3 §2.1.4，CR-2026-002）：返回 FP32 y（FP8_RNE 前）。

    x = dec(T[s][i][j])（FP32）；
    e = expf(FP32_RNE(-x))；s = FP32_RNE(e + 1)；q = recip(s)；
    y = FP32_RNE(x * q)。每步单次 FP32 RNE（numpy float32 运算即 IEEE RNE），
    复用 §2.1.2 定长 expf/recip，零改动。
    特例（机械链自然导出，逐一验证过）：
      x=NaN  -> NaN（FP8_RNE -> 0x7F）；x=+INF -> e=0 -> q=0.5 -> y=+INF（-> 0x7E）；
      x=-INF -> e=+INF -> q=0 -> y=-INF x 0 = NaN（-> 0x7F）；
      x=+0   -> y=+0（-> 0x00）；x=-0 -> y=-0（-> 0x80）。
    FP8 舍入（RNE、饱和 ±448、NaN->0x7F）由调用方 encode_e4m3 完成。
    """
    x = F(x)
    with np.errstate(over="ignore", invalid="ignore"):
        e = expf(F(-x))                       # e = expf(FP32_RNE(-x))（取负精确）
        s = F(e + ONE)                        # s = FP32_RNE(e + 1)
        q = recip(s)                          # q = recip(s)（§2.1.2 定长）
        y = F(x * q)                          # y = FP32_RNE(x x q)（INF x 0 -> NaN）
    return y
