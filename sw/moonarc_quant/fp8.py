# -*- coding: utf-8 -*-
"""FP8 E4M3 (OCP) 编解码器 —— bit-exact，纯标准库。

格式定义（docs/数值格式规范-v0.1.md）：
    1 位符号 + 4 位指数（bias 7）+ 3 位尾数
    指数场 15 & 尾数 7 = NaN（0x7F/0xFF）；最大有限值 448.0（指数 15 尾数 6）
    最小规格化数 2^-6；次规格化数网格 2^-9（尾数 k * 2^-9，k=0..7）
舍入：round-to-nearest-even（RNE）；溢出：饱和到 ±448.0。
"""
import math
import struct

SIGN_BIT = 0x80
E4M3_MAX = 448.0
E4M3_MIN_NORMAL = 2.0 ** -6   # 0.015625
E4M3_MIN_SUB = 2.0 ** -9      # 0.001953125
NAN_CODE = 0x7F
SAT_CODE = 0x7E               # 指数15 尾数6 = 448.0
SUB_SCALE = 512.0             # 1 / 2^-9


def _f32_bits(x: float) -> int:
    """把 Python float 按 float32 精度取位型（先降精度到 f32 再取位）。"""
    return struct.unpack(">I", struct.pack(">f", x))[0]


def _bits_f32(b: int) -> float:
    return struct.unpack(">f", struct.pack(">I", b))[0]


def encode_e4m3(x) -> int:
    """float -> E4M3 8-bit 编码（0..255）。

    NaN -> 0x7F；|x| > 448 或 inf -> 饱和 0x7E（负数 0xFE）；
    舍入 RNE；次规格化区间精确走 2^-9 网格舍入。
    """
    x = float(x)
    if math.isnan(x):
        return NAN_CODE
    sign = SIGN_BIT if math.copysign(1.0, x) < 0 else 0
    a = abs(x)
    try:
        a = _bits_f32(_f32_bits(a))          # 视为 f32 输入（硬件输入即 f32/fp8 通路）
    except OverflowError:
        return sign | SAT_CODE
    if math.isinf(a) or a > E4M3_MAX:
        return sign | SAT_CODE
    if a == 0.0:
        return sign
    if a < E4M3_MIN_NORMAL:
        # 次规格化/下溢区间：网格 2^-9，缩放 512 是 2 的幂，f32 精确无损
        scaled = a * SUB_SCALE
        i = math.floor(scaled)
        frac = scaled - i
        if frac > 0.5 or (frac == 0.5 and (i & 1)):
            i += 1
        if i >= 8:
            return sign | 0x08               # 进位到最小规格化数 2^-6
        return sign | int(i)
    # 规格化区间：f32 的 (e, m) -> E4M3 的 (ee, q)
    bits = _f32_bits(a)
    e = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    ee = (e - 127) + 7
    q = m >> 20
    rem = m & 0xFFFFF
    if rem > 0x80000 or (rem == 0x80000 and (q & 1)):
        q += 1
        if q == 8:
            q = 0
            ee += 1
    if ee > 15:
        return sign | SAT_CODE
    if ee == 15 and q == 7:
        return sign | SAT_CODE               # NaN 码保留，饱和不占用
    return sign | (ee << 3) | q


def decode_e4m3(code: int) -> float:
    """E4M3 8-bit 编码 -> float（所有有限值可被 f32 精确表示）。"""
    code = int(code) & 0xFF
    sign = -1.0 if code & SIGN_BIT else 1.0
    ee = (code >> 3) & 0xF
    m3 = code & 0x7
    if ee == 15 and m3 == 7:
        return math.nan
    if ee == 0:
        v = m3 * E4M3_MIN_SUB
    else:
        v = (1.0 + m3 / 8.0) * (2.0 ** (ee - 7))
    return sign * v
