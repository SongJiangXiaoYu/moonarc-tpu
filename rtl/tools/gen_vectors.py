#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Moonarc MTX 黄金向量生成器（rtl/tools/gen_vectors.py）

复用 sw/moonarc_quant/fp8.py 的 encode_e4m3 / decode_e4m3（bit-exact 参考），
为以下被测对象生成随机 + 边界测试向量，输出 tb 可读的 hex 文件到 rtl/tb/vectors/：

  - fp8_e4m3_mul : FP8 E4M3 x FP8 E4M3 -> FP32（穷举 256x256）
  - fp32_add     : FP32 + FP32，RNE（NaN 规范 0x7FC00000）
  - fp32_to_fp8  : FP32 -> E4M3，RNE，饱和 +-448，NaN -> 0x7F
  - mac_seq/TMMACC: C += Ta x Tb（8x8x8，k=0..7 固定顺序 FP32 RNE 累加）
  - TADD         : FP8 解码 -> FP32 加 -> RNE 回 E4M3
  - TCONV        : FP32 -> E4M3 RNE
  - core_top 集成程序：TLOAD x2 -> TZERO -> TMMACC -> TCONV -> TSTORE
                     TLOAD x2 -> TADD -> TSTORE（含内存黄金结果）

文件均为每行一个 hex token（$readmemh 直接可读）：
  *_a.txt/*_b.txt/*_exp.txt 等；字节向量 2 位 hex，FP32 向量 8 位 hex。
"""
import math
import os
import random
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RTL_DIR = os.path.dirname(HERE)
ROOT_DIR = os.path.dirname(RTL_DIR)
SW_DIR = os.path.join(ROOT_DIR, 'sw')
sys.path.insert(0, SW_DIR)

from moonarc_quant.fp8 import encode_e4m3, decode_e4m3  # noqa: E402

VEC_DIR = os.path.join(RTL_DIR, 'tb', 'vectors')
os.makedirs(VEC_DIR, exist_ok=True)

random.seed(20261204)


# ---------------------------------------------------------------- FP32 helpers
def f32_bits(x):
    """Python float -> FP32 位型（RNE 降精度）。"""
    return struct.unpack('>I', struct.pack('>f', float(x)))[0]


def bits_f32(b):
    return struct.unpack('>f', struct.pack('>I', b & 0xFFFFFFFF))[0]


def is_nan_bits(b):
    return (b & 0x7F800000) == 0x7F800000 and (b & 0x007FFFFF) != 0


def fadd_bits(ba, bb):
    """IEEE-754 单精度加法（RNE）；NaN 一律规范为 0x7FC00000。"""
    if is_nan_bits(ba) or is_nan_bits(bb):
        return 0x7FC00000
    if ((ba & 0x7FFFFFFF) == 0x7F800000 and (bb & 0x7FFFFFFF) == 0x7F800000
            and ((ba ^ bb) & 0x80000000)):
        return 0x7FC00000  # inf - inf -> NaN
    with np.errstate(all='ignore'):
        s = np.float32(bits_f32(ba)) + np.float32(bits_f32(bb))
    r = f32_bits(float(s))
    return 0x7FC00000 if is_nan_bits(r) else r


def fmul_fp8_bits(ca, cb):
    """FP8 E4M3 x FP8 E4M3 -> FP32 精确乘积（NaN -> 0x7FC00000）。"""
    fa = decode_e4m3(ca)
    fb = decode_e4m3(cb)
    if math.isnan(fa) or math.isnan(fb):
        return 0x7FC00000
    p = fa * fb  # f64 精确；乘积（8bit 尾数）本身即 FP32 可精确表示
    return f32_bits(p)


def enc_f32_bits(b):
    """FP32 位型 -> E4M3 编码（NaN -> 0x7F，溢出饱和 0x7E/0xFE）。"""
    return encode_e4m3(bits_f32(b))


# ------------------------------------------------------------------ file write
def whex(name, words):
    with open(os.path.join(VEC_DIR, name), 'w') as f:
        for w in words:
            f.write('%08X\n' % (int(w) & 0xFFFFFFFF))


def bhex(name, bs):
    with open(os.path.join(VEC_DIR, name), 'w') as f:
        for b in bs:
            f.write('%02X\n' % (int(b) & 0xFF))


# --------------------------------------------------- 1) fp8_e4m3_mul: 穷举
print('gen: fp8 mul (exhaustive 256x256)...')
mul_a, mul_b, mul_p = [], [], []
for ca in range(256):
    for cb in range(256):
        mul_a.append(ca)
        mul_b.append(cb)
        mul_p.append(fmul_fp8_bits(ca, cb))
bhex('mul_a.txt', mul_a)
bhex('mul_b.txt', mul_b)
whex('mul_exp.txt', mul_p)
print('  %d vectors' % len(mul_a))

# ------------------------------------------------------------ 2) fp32_add
print('gen: fp32 add...')
add_pairs = []


def addp(a, b):
    add_pairs.append((a & 0xFFFFFFFF, b & 0xFFFFFFFF))


# 零与符号组合
for za in (0x00000000, 0x80000000):
    for zb in (0x00000000, 0x80000000):
        addp(za, zb)
# 精确相消 -> +0
for w in (0x3F800000, 0x40490FDB, 0x7F7FFFFF, 0x00800000,
          0x00000001, 0x80000001, 0x42FE0000):
    addp(w, w ^ 0x80000000)
# RNE tie 用例（半 ulp 舍入到偶数）
addp(0x3F800000, 0x33800000)   # 1.0 + 2^-24  -> tie -> 1.0（偶）
addp(0x3F800001, 0x33800000)   # tie -> 上入 0x3F800002（偶）
addp(0x3F800003, 0x33800000)   # tie -> 上入 0x3F800004（偶）
addp(0x3F800000, 0x33000000)   # 1.0 + 2^-25 -> 舍去 -> 1.0
addp(0x3F800001, 0x33000000)   # 舍去 -> 0x3F800001
# 进位/溢出
addp(0x3F800000, 0x3F800000)   # 1+1 = 2
addp(0x7F7FFFFF, 0x7F7FFFFF)   # max+max -> inf
addp(0x7F7FFFFF, 0x7F000000)
addp(0x7F800000, 0x7F800000)   # inf+inf
addp(0xFF800000, 0xFF800000)   # -inf+-inf
addp(0x7F800000, 0xFF800000)   # inf-inf -> NaN
addp(0x7FC00000, 0x3F800000)   # NaN
addp(0x7F800000, 0x3F800000)   # inf+1
addp(0x00000000, 0xFF800000)   # 0 + -inf
# 次规格化
addp(0x00000001, 0x00000001)
addp(0x007FFFFF, 0x00000001)   # 次规格化 -> 最小规格化进位
addp(0x00800000, 0x80000001)
addp(0x00000001, 0x80000001)   # -> +0
addp(0x00000003, 0x80000001)
# 大指数差（shortcut 路径）
addp(0x3F800000, 0x00000001)
addp(0x3F800000, 0x0B800000)
addp(0x4B800000, 0x00000001)
addp(0x4B800000, 0x80000001)
# 随机（含 NaN/inf/次规格化全域）
for _ in range(2500):
    addp(random.getrandbits(32), random.getrandbits(32))

whex('add_a.txt', [p[0] for p in add_pairs])
whex('add_b.txt', [p[1] for p in add_pairs])
whex('add_exp.txt', [fadd_bits(p[0], p[1]) for p in add_pairs])
print('  %d vectors' % len(add_pairs))

# --------------------------------------------------------- 3) fp32_to_fp8
print('gen: fp32 -> fp8 convert...')
cnv_vals = []


def cnv(w):
    cnv_vals.append(w & 0xFFFFFFFF)


directed_f = [
    0.0, -0.0, 448.0, -448.0, 447.0, 449.0, 452.0, 460.0, 464.0, 472.0,
    476.0, 478.0, 479.0, 480.0, 482.0, 496.0, 512.0, -512.0,
    2.0 ** -6, -(2.0 ** -6), 2.0 ** -6 - 2.0 ** -29,
    2.0 ** -7, 2.0 ** -9, 2.0 ** -10, 2.0 ** -11,
    0.5 * 2.0 ** -9, 2.5 * 2.0 ** -9, 3.5 * 2.0 ** -9, 4.5 * 2.0 ** -9,
    7.5 * 2.0 ** -9, 7.0 * 2.0 ** -9,
    1.0, -1.0, 1.5, 0.0625, 384.0, 192.0, 224.0, 1e30, -1e30,
    math.inf, -math.inf, math.nan,
    2.0 ** -126, 2.0 ** -149, 1e-40, -1e-40, 3.0 * 2.0 ** -9,
]
for f in directed_f:
    cnv(f32_bits(f))
    cnv(f32_bits(f) ^ 0x80000000)
for _ in range(2000):
    cnv(random.getrandbits(32))

whex('cnv_x.txt', cnv_vals)
bhex('cnv_exp.txt', [enc_f32_bits(w) for w in cnv_vals])
print('  %d vectors' % len(cnv_vals))


# ------------------------------------------------------------ 指令级黄金模型
def tmmacc_tile(ta, tb, cinit):
    """C[i][j] = RNE 累加 k=0..7 的 FP8 乘积（固定顺序），C 初值 cinit。"""
    cout = []
    for i in range(8):
        for j in range(8):
            acc = cinit[i * 8 + j]
            for k in range(8):
                p = fmul_fp8_bits(ta[i * 8 + k], tb[k * 8 + j])
                acc = fadd_bits(acc, p)
            cout.append(acc)
    return cout


def tadd_tile(ta, tb):
    out = []
    for e in range(64):
        s = np.float32(decode_e4m3(ta[e])) + np.float32(decode_e4m3(tb[e]))
        out.append(encode_e4m3(float(s)))
    return out


def tconv_tile(cwords):
    return [enc_f32_bits(w) for w in cwords]


def tile_words(bs):
    """64 字节 tile -> 16 个 FP32/内存小端字。"""
    return [bs[4 * w] | (bs[4 * w + 1] << 8) |
            (bs[4 * w + 2] << 16) | (bs[4 * w + 3] << 24) for w in range(16)]


# ------------------------------- 4) mac_seq / TMMACC 用例（tile 级 64 字节）
print('gen: TMMACC tiles...')
mac_ta, mac_tb, mac_ci, mac_ce = [], [], [], []


def mac_case(ta, tb, ci):
    global mac_ta, mac_tb, mac_ci, mac_ce
    mac_ta += ta
    mac_tb += tb
    mac_ci += ci
    mac_ce += tmmacc_tile(ta, tb, ci)


# 1) 随机 tile + C=0
mac_case([random.getrandbits(8) for _ in range(64)],
         [random.getrandbits(8) for _ in range(64)], [0] * 64)
# 2) 边界最大值 448 x 448
mac_case([0x7E] * 64, [0x7E] * 64, [0] * 64)
# 3) 全零 x 随机
mac_case([0x00] * 64, [random.getrandbits(8) for _ in range(64)], [0] * 64)
# 4) NaN 传播
ta4 = [0x38] * 64
ta4[0] = 0x7F
ta4[9] = 0xFF
tb4 = [0x38] * 64
tb4[17] = 0x7F
mac_case(ta4, tb4, [0] * 64)
# 5) 最小次规格化 2^-9 x 2^-9
mac_case([0x01] * 64, [0x01] * 64, [0] * 64)
# 6) 非零 C 初值累加（含 -0 / NaN 初值）
ci6 = [f32_bits((random.random() - 0.5) * 100.0) for _ in range(64)]
ci6[3] = 0x80000000
ci6[4] = 0x7FC00000
mac_case([random.getrandbits(8) for _ in range(64)],
         [random.getrandbits(8) for _ in range(64)], ci6)

bhex('mac_ta.txt', mac_ta)
bhex('mac_tb.txt', mac_tb)
whex('mac_cinit.txt', mac_ci)
whex('mac_cexp.txt', mac_ce)
print('  %d cases' % (len(mac_ta) // 64))

# ------------------------------------------------------------- 5) TADD tiles
print('gen: TADD tiles...')
tadd_a, tadd_b, tadd_e = [], [], []


def tadd_case(ta, tb):
    global tadd_a, tadd_b, tadd_e
    tadd_a += ta
    tadd_b += tb
    tadd_e += tadd_tile(ta, tb)


# 1) 随机
tadd_case([random.getrandbits(8) for _ in range(64)],
          [random.getrandbits(8) for _ in range(64)])
# 2) 饱和 / NaN / 零
ta2 = [0x7E, 0xFE, 0x7F, 0x00, 0x80, 0x38, 0x01, 0x07] * 8
tb2 = [0x7E, 0x7E, 0x38, 0x80, 0x00, 0x38, 0x01, 0x08] * 8
tadd_case(ta2, tb2)
# 3) RNE tie：1.0 + 2^-4 = 1.0625 恰在 1.0/1.125 中点 -> 偶 1.0
tadd_case([0x38] * 64, [0x18] * 64)
# 4) 边界混合（含负数饱和）
ta4 = [0x7E, 0xFE, 0x38, 0xB8, 0x07, 0x87, 0x02, 0x82] * 8
tb4 = [0x38, 0x38, 0x3C, 0x3C, 0x07, 0x07, 0x82, 0x02] * 8
tadd_case(ta4, tb4)

bhex('tadd_a.txt', tadd_a)
bhex('tadd_b.txt', tadd_b)
bhex('tadd_exp.txt', tadd_e)
print('  %d cases' % (len(tadd_a) // 64))

# ----------------------------------------------------------- 6) TCONV tiles
print('gen: TCONV tiles...')
tconv_c, tconv_e = [], []


def tconv_case(words):
    global tconv_c, tconv_e
    tconv_c += words
    tconv_e += tconv_tile(words)


# 1) 随机 FP32
tconv_case([random.getrandbits(32) for _ in range(64)])
# 2) 边界值（饱和/NaN/次规格化/tie）
edge = [f32_bits(f) for f in [
    448.0, -448.0, 449.0, 464.0, 480.0, 512.0, math.inf, -math.inf,
    math.nan, 0.0, -0.0, 2.0 ** -9, 2.0 ** -10, 2.0 ** -6,
    2.0 ** -149, 1e-45, 3.5 * 2.0 ** -9, 7.5 * 2.0 ** -9,
]]
edge = edge + [w ^ 0x80000000 for w in edge]
tconv_case(edge + [0] * (64 - len(edge)))
# 3) 累加器典型量级
tconv_case([f32_bits((random.random() - 0.5) * 2e6) for _ in range(64)])

whex('tconv_c.txt', tconv_c)
bhex('tconv_exp.txt', tconv_e)
print('  %d cases' % (len(tconv_c) // 64))

# ------------------------------------------------ 7) core_top 集成程序数据
print('gen: integration program...')
# 内存布局（字节地址）：
#   0x1000: 程序1 tile A -> T0    0x1040: 程序1 tile B -> T1
#   0x1080: 程序1 TSTORE 目标（T2 = TCONV(TZERO后 T0xT1)）
#   0x1100: 程序2 tile A2 -> T0   0x1140: 程序2 tile B2 -> T1
#   0x1180: 程序2 TSTORE 目标（T2 = TADD(T0,T1)）
A1 = [random.getrandbits(8) for _ in range(64)]
B1 = [random.getrandbits(8) for _ in range(64)]
A2 = [random.getrandbits(8) for _ in range(64)]
B2 = [random.getrandbits(8) for _ in range(64)]

prog1_t2 = [enc_f32_bits(c) for c in tmmacc_tile(A1, B1, [0] * 64)]
prog2_t2 = tadd_tile(A2, B2)

words_init = (tile_words(A1) + tile_words(B1) +
              [0xDEADBEEF] * 16 +          # 0x1080 目标区（应被覆盖）
              [0x0BADCAFE] * 16 +          # 0x10C0 填充
              tile_words(A2) + tile_words(B2))  # 0x1100 / 0x1140
whex('prog_mem.txt', words_init)           # 起始字地址 1024 (0x1000)
whex('exp_mem1.txt', tile_words(prog1_t2))  # 0x1080
whex('exp_mem2.txt', tile_words(prog2_t2))  # 0x1180
print('  prog_mem %d words, exp_mem1/2 16 words' % len(words_init))

print('done. vectors ->', VEC_DIR)
