# -*- coding: utf-8 -*-
"""ISA v0.2 2.1.2 定长迭代算法的 bit-exact 参考 + 黄金向量生成（recip/rsqrt）。
参考实现 = 文档算法逐步 FP32 RNE（numpy float32 运算即 IEEE RNE）。
"""
import struct

import numpy as np

F = np.float32
C_TABLE = [0x3F800000, 0x3F4CCCCD, 0x3F266666, 0x3F147AE1]   # 种子表（文档）
ONE = F(1.0)          # 0x3F800000
TWO = F(2.0)          # 0x40000000
HALF = F(0.5)         # 0x3F000000
ONEHALF = F(1.5)      # 0x3FC00000


def bits(x):
    return struct.unpack('<I', struct.pack('<f', np.float32(x)))[0]


def frombits(b):
    return np.float32(struct.unpack('<f', struct.pack('<I', b & 0xFFFFFFFF))[0])


def expscale(y, n):
    """FP32_RNE(y * 2^n)：指数域加 n + 规格化 RNE（含次规格化），溢出饱和。"""
    y = F(y)
    if np.isnan(y):
        return frombits(0x7FC00000)
    b = bits(y)
    sign = b >> 31
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    if e == 0 and m == 0:
        return F(0.0) if sign == 0 else F(-0.0)     # ±0 × 2^n = ±0
    if e == 0xFF:
        return y                                      # ±INF/NaN 保持（NaN 已处理）
    # 规格化值：直接用 numpy 乘法实现（y * 2.0**n 单次 RNE）—— 2^n 幂乘即指数调整，
    # 但为严格 RNE（含次规格化中转），用 ldexp 语义 = 精确缩放后一次舍入
    # numpy: y * np.ldexp(1.0, n) 可能中间溢出；改用逐次精确缩放：
    return _scale_exact(y, n)


def _scale_exact(y, n):
    """精确乘 2^n 后一次舍入到 FP32：用 Python float（双精度足够承载 FP32+缩放）"""
    import math
    val = math.ldexp(float(y), n)
    if math.isnan(val):
        return frombits(0x7FC00000)
    if val > 3.4028234663852886e38:
        return frombits(0x7F7FFFFF if val > 0 else 0xFF7FFFFF)
    if val < -3.4028234663852886e38:
        return frombits(0xFF7FFFFF)
    # 次规格化区域：双精度→fp32 单次舍入（numpy astype 即 RNE）
    return np.float32(val)


def _norm_parts(x):
    """返回 (sign, E, f_u32)：x = 1.f x 2^E（次规格化先规格化；f 为 23 位小数）。"""
    b = bits(x)
    sign = b >> 31
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    if e == 0:
        # 次规格化：0.m x 2^-126 -> 1.f x 2^E
        if m == 0:
            return sign, 0, 0
        shift = 0
        while (m & 0x400000) == 0:
            m <<= 1
            shift += 1
        # 此时 m = 0.1xxx：再左移一位进 1.f 形式
        m = (m << 1) & 0x7FFFFF
        E = -127 - shift
    else:
        E = e - 127
    return sign, E, m


def recip_ref(x):
    """文档 2.1.2 recip：3 次 NR，种子表 c[i]（i=尾数高 2 位）。"""
    x = F(x)
    if np.isnan(x):
        return frombits(0x7FC00000)
    sign, E, m = _norm_parts(x)
    b = bits(x)
    if (b & 0x7FFFFFFF) == 0:                       # ±0
        return frombits(0x7F800000 | (sign << 31))
    if (b & 0x7F800000) == 0x7F800000:              # ±INF
        return F(-0.0) if sign else F(0.0)
    i = (m >> 21) & 0x3
    y = expscale(frombits(C_TABLE[i]), -E)
    for _ in range(3):
        t1 = F(x * y)                               # RNE
        t2 = F(TWO - t1)                            # RNE
        y = F(y * t2)                               # RNE
    return y


def rsqrt_ref(x):
    """文档 2.1.2 rsqrt：y0 = expscale(1.0, -floor(E/2))，3 次 NR。"""
    x = F(x)
    if np.isnan(x):
        return frombits(0x7FC00000)
    b = bits(x)
    if (b & 0x7FFFFFFF) == 0:                       # +0 -> +INF；-0 -> -INF?
        # 文档：x=0 -> +INF
        return frombits(0x7F800000)
    if b >> 31:                                     # x < 0
        return frombits(0x7FC00000)
    if (b & 0x7F800000) == 0x7F800000:              # +INF -> +0
        return F(0.0)
    sign, E, m = _norm_parts(x)
    q = E >> 1 if E >= 0 else -((-E + 1) >> 1) if False else (E // 2)   # floor(E/2)
    y = expscale(ONE, -q)
    for _ in range(3):
        t1 = F(x * y)                               # RNE
        t2 = F(t1 * y)                              # RNE
        t3 = F(HALF * t2)                           # RNE
        t4 = F(ONEHALF - t3)                        # RNE
        y = F(y * t4)                               # RNE
    return y


def gen_vectors():
    rng = np.random.default_rng(2027)
    lines_r, lines_s = [], []

    def add(v):
        x = F(v)
        lines_r.append(f"{bits(x):08x} {bits(recip_ref(x)):08x}")
        lines_s.append(f"{bits(x):08x} {bits(rsqrt_ref(x)):08x}")

    for v in [0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 4.0, 0.25, np.inf, -np.inf, np.nan,
              3.4e38, 1.2e-38, 1e-45, 2**-149, 448.0, -448.0, 0.9999999, 1.0000001]:
        add(v)
    bits_r = rng.integers(0, 2**32, 4000, dtype=np.uint64).astype(np.uint32)
    for bb in bits_r:
        add(frombits(int(bb)))
    # 正值密集（rsqrt 有效域）
    pos = rng.uniform(-60, 60, 1500)
    for v in pos:
        add(F(2.0 ** v))
    return lines_r, lines_s


if __name__ == "__main__":
    import os
    os.makedirs("rtl/tb/vectors", exist_ok=True)
    lr, ls = gen_vectors()
    open("rtl/tb/vectors/fp32_recip.txt", "w").write("\n".join(lr) + "\n")
    open("rtl/tb/vectors/fp32_rsqrt.txt", "w").write("\n".join(ls) + "\n")
    print("recip vectors:", len(lr), " rsqrt vectors:", len(ls))
