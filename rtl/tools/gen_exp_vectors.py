# -*- coding: utf-8 -*-
"""ISA v0.2 2.1.2 expf 的 bit-exact 参考 + 黄金向量生成。
逐步 FP32 RNE（numpy float32 运算即 IEEE RNE）；n 钳位 ±2048（文档约定）。
"""
import struct

import numpy as np

F = np.float32
LN2C = frombits = None  # placeholder

def bits(x):
    return struct.unpack('<I', struct.pack('<f', np.float32(x)))[0]


def frombits(b):
    return np.float32(struct.unpack('<f', struct.pack('<I', b & 0xFFFFFFFF))[0])


LN2C = frombits(0x3F317218)
INVLN2 = frombits(0x3FB8AA3B)
C = [frombits(0x3C088889), frombits(0x3D2AAAAB), frombits(0x3E2AAAAB),
     frombits(0x3F000000), frombits(0x3F800000)]      # c5,c4,c3,c2,c1
ONE = F(1.0)


def scale_exact(y, n):
    """expscale（与 gen_iter_vectors 同）：ldexp 精确缩放单次舍入；溢出±max。"""
    import math
    try:
        val = math.ldexp(float(y), n)     # 精确 2^n 缩放
    except OverflowError:
        val = math.inf if float(y) > 0 or n > 0 else -math.inf
        if float(y) == 0.0:
            val = 0.0
    if math.isnan(val):
        return frombits(0x7FC00000)
    if val > 3.4028234663852886e38:
        return frombits(0x7F7FFFFF)
    if val < -3.4028234663852886e38:
        return frombits(0xFF7FFFFF)
    return np.float32(val)


def rne_int(v):
    """FP32 -> int32 就近取整 ties-to-even；非有限值按符号钳位。"""
    import math
    f = float(v)
    if math.isnan(f):
        return 0
    if math.isinf(f):
        return 2**31 - 1 if f > 0 else -2**31
    r = round(f)                  # Python round = ties-to-even ✓
    if r > 2**31 - 1:
        r = 2**31 - 1
    if r < -2**31:
        r = -2**31
    return r


def expf_ref(x):
    x = F(x)
    if np.isnan(x):
        return frombits(0x7FC00000)
    b = bits(x)
    if (b & 0x7F800000) == 0x7F800000:
        if b >> 31:
            return F(0.0)                 # -INF -> 0
        return frombits(0x7F800000)       # +INF -> +INF
    t = F(x * INVLN2)                     # RNE
    n = rne_int(t)
    n = max(-2048, min(2048, n))          # 钳位约定
    nf = F(n)
    p1 = F(nf * LN2C)                     # RNE
    r = F(x - p1)                         # RNE
    u = C[0]
    u = F(F(u * r) + C[1])
    u = F(F(u * r) + C[2])
    u = F(F(u * r) + C[3])
    u = F(F(u * r) + C[4])
    P = F(F(u * r) + ONE)
    return scale_exact(P, n)


def gen_vectors():
    rng = np.random.default_rng(2028)
    lines = []

    def add(v):
        x = F(v)
        lines.append(f"{bits(x):08x} {bits(expf_ref(x)):08x}")

    for v in [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 10.0, -10.0, 20.0, -20.0,
              np.inf, -np.inf, np.nan, 88.7, -88.7, 100.0, -100.0,
              3.4e38, -3.4e38, 1e-45, 2**-149, 0.6931472, -0.6931472]:
        add(v)
    bb = rng.integers(0, 2**32, 6000, dtype=np.uint64).astype(np.uint32)
    for b in bb:
        add(frombits(int(b)))
    for v in rng.uniform(-90, 90, 2000):
        add(F(v))
    return lines


if __name__ == "__main__":
    import os
    os.makedirs("rtl/tb/vectors", exist_ok=True)
    lv = gen_vectors()
    open("rtl/tb/vectors/fp32_exp.txt", "w").write("\n".join(lv) + "\n")
    print("exp vectors:", len(lv))
