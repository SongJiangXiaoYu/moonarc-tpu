# -*- coding: utf-8 -*-
"""ISA v0.2/v0.3 元素级指令的 bit-exact 参考 + 黄金向量生成。
TEWMUL / TSCAL / TRMSNORM / TSOFTMAX（v0.2 §2.1.3）、TSILU（v0.3 §2.1.4）
—— 全部按文档逐步 FP32 RNE。
输出：rtl/tb/vectors/elem_{tewmul,tscal,trmsnorm,tsoftmax,tsilu}.txt
  格式：每行 = 64 字节 A tile hex + 64 字节 B tile hex + 64 字节 期望 T[d] hex（TSCAL 额外前置标量 hex）
  TSILU/TRMSNORM/TSOFTMAX 为单输入：64 字节 Ts tile hex + 64 字节 期望 T[d] hex。
生成后 main() 自验 elem_tsilu.txt 黄金链自洽（生成参考 gen_*_ref vs
sw/moonarc_isa.silu_f32 独立实现，逐行逐元素对拍）。
"""
import struct

import numpy as np

F = np.float32


def b8(x):
    return struct.unpack('<B', struct.pack('<f', np.float32(x)))[0] if False else None


def bits32(x):
    return struct.unpack('<I', struct.pack('<f', np.float32(x)))[0]


def frombits32(b):
    return np.float32(struct.unpack('<f', struct.pack('<I', b & 0xFFFFFFFF))[0])


def enc_e4m3(v):
    """FP32 -> E4M3 字节（RNE、饱和±448、NaN->0x7F）——moonarc_quant 同义。"""
    v = F(v)
    if np.isnan(v):
        return 0x7F
    if v >= 448.0:
        return 0x7E
    if v <= -448.0:
        return 0xFE
    if v == 0.0:
        return 0x80 if np.signbit(v) else 0x00
    b = bits32(v)
    s = b >> 31
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    # v = 1.m x 2^(e-127)（次规格化先规格化；本实验值域简单，直接走精确表+RNE 数学）
    # 用数学法：E4M3 候选 = 网格 2^k * (1 + i/8)
    import math
    av = abs(float(v))
    k = math.floor(math.log2(av)) if av > 0 else 0
    for kk in (k, k + 1):
        step = 2.0 ** (kk - 3)
        q = round(av / step)            # ties-to-even
        if 1 <= q <= 15 or (kk == -9 and q <= 7):   # 正规网格或次规格化
            val = q * step
            if abs(val - av) < abs((q - 1) * step - av) or True:
                pass
    # 直接用 moonarc_quant 黄金模型
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'sw'))
    from moonarc_quant.fp8 import encode_e4m3, decode_e4m3
    return encode_e4m3(float(v))


def dec_e4m3(code):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'sw'))
    from moonarc_quant.fp8 import decode_e4m3
    return np.float32(decode_e4m3(code))


# 复用定长算法参考（expscale/recip/rsqrt/expf）
sys_path_done = False


def _load_iters():
    import sys, os
    d = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, d)
    import gen_iter_vectors as gi
    import gen_exp_vectors as ge
    return gi, ge


GI, GE = _load_iters()
recip_ref = GI.recip_ref
rsqrt_ref = GI.rsqrt_ref
expf_ref = GE.expf_ref
scale_exact = GI.expscale


def tewmul_ref(ta, tb):
    return [enc_e4m3(dec_e4m3(a) * dec_e4m3(b)) for a, b in zip(ta, tb)]


def tscal_ref(ta, scalar):
    return [enc_e4m3(dec_e4m3(a) * F(scalar)) for a in ta]


def trmsnorm_ref(ts):
    out = []
    for i in range(8):
        row = ts[i * 8:(i + 1) * 8]
        acc = F(0.0)
        for j in range(8):                              # j=0..7 固定顺序
            p = F(dec_e4m3(row[j]) * dec_e4m3(row[j]))  # 精确积
            acc = F(acc + p)
        m = F(acc * frombits32(0x3E000000))             # x 1/8（勘误后常数）
        g = rsqrt_ref(m)
        for j in range(8):
            out.append(enc_e4m3(F(F(dec_e4m3(row[j]) * g))))
    return out


def tsoftmax_ref(ts):
    out = []
    for i in range(8):
        row = ts[i * 8:(i + 1) * 8]
        vals = [dec_e4m3(c) for c in row]
        if any(np.isnan(v) for v in vals):
            out += [0x7F] * 8
            continue
        M = max(vals)                                    # FP32 max（数值）
        e = []
        for j in range(8):
            e.append(expf_ref(F(vals[j] - F(M))))         # r = x - M（FP32 RNE）
        S = F(0.0)
        for j in range(8):
            S = F(S + e[j])
        q = recip_ref(S)
        for j in range(8):
            out.append(enc_e4m3(F(F(e[j]) * q)))
    return out

def tsilu_ref(ts):
    """ISA v0.3 §2.1.4 TSILU：x=dec；e=expf(FP32_RNE(-x))；s=FP32_RNE(e+1)；
    q=recip(s)；y=FP32_RNE(x*q)；T[d]=FP8_RNE(y)。
    特例（机械链导出）：NaN->0x7F；+INF->0x7E；-INF->0x7F；±0->0x00/0x80。
    （E4M3 无 INF 码，INF 特例由 main() 自验在 FP32 标量层钉住。）"""
    out = []
    for c in ts:
        x = dec_e4m3(c)
        e = expf_ref(F(-x))                   # e = expf(FP32_RNE(-x))（取负精确）
        s = F(e + F(1.0))                     # s = FP32_RNE(e + 1)
        q = recip_ref(s)                      # q = recip(s)
        with np.errstate(invalid="ignore"):
            y = F(F(x) * q)                   # y = FP32_RNE(x x q)（-INF x 0 -> NaN）
        out.append(enc_e4m3(y))
    return out


def hexline(bs):
    return "".join(f"{b:02x}" for b in bs)


def main():
    import os
    os.makedirs("rtl/tb/vectors", exist_ok=True)
    rng = np.random.default_rng(2029)

    def rnd_tile():
        return [int(rng.integers(0, 256)) for _ in range(64)]

    def rnd_fp8_tile():
        # 以真实 FP8 值域为主（含边界码）
        codes = [0x00, 0x80, 0x38, 0x40, 0x7E, 0xFE, 0x7F, 0xFF,
                 0x01, 0x81, 0x39, 0xB8]
        return [codes[int(rng.integers(0, len(codes)))] if rng.random() < 0.2
                else int(rng.integers(0, 256)) for _ in range(64)]

    lines = {"tewmul": [], "tscal": [], "trmsnorm": [], "tsoftmax": [], "tsilu": []}
    N = 300
    for _ in range(N):
        ta = rnd_fp8_tile()
        tb = rnd_fp8_tile()
        lines["tewmul"].append(hexline(ta) + " " + hexline(tb) + " " +
                               hexline(tewmul_ref(ta, tb)))
        sc = frombits32(int(rng.integers(0, 2**32, dtype=np.uint32)))
        lines["tscal"].append(f"{bits32(sc):08x} " + hexline(ta) + " " +
                              hexline(tscal_ref(ta, sc)))
        ts = rnd_fp8_tile()
        lines["trmsnorm"].append(hexline(ts) + " " + hexline(trmsnorm_ref(ts)))
        lines["tsoftmax"].append(hexline(ts) + " " + hexline(tsoftmax_ref(ts)))

    # TSILU（v0.3）：NaN/±0/±448/极值边角在前 22 行全同码 tile + 2 行混布角点 tile，
    # 其余 276 行为角点码偏置随机 tile（NaN(0x7F/0xFF)/±0(0x00/0x80)/±448(0x7E/0xFE)/
    # 最小次规格化(0x01/0x81)/最小规格化(0x08/0x88) 等必现）。
    corner_codes = [0x7F, 0xFF, 0x00, 0x80, 0x7E, 0xFE, 0x01, 0x81,
                    0x07, 0x87, 0x08, 0x88, 0x38, 0xB8, 0x39, 0xB9,
                    0x40, 0xC0, 0x7D, 0xFD, 0x37, 0xB7]
    tsilu_tiles = [[c] * 64 for c in corner_codes]
    tsilu_tiles.append([corner_codes[k % len(corner_codes)] for k in range(64)])
    tsilu_tiles.append([corner_codes[(7 * k + 3) % len(corner_codes)] for k in range(64)])
    while len(tsilu_tiles) < N:
        tsilu_tiles.append(rnd_fp8_tile())
    for ts in tsilu_tiles[:N]:
        lines["tsilu"].append(hexline(ts) + " " + hexline(tsilu_ref(ts)))

    for k, v in lines.items():
        open(f"rtl/tb/vectors/elem_{k}.txt", "w").write("\n".join(v) + "\n")
        print(k, len(v))

    verify_tsilu_vectors("rtl/tb/vectors/elem_tsilu.txt")


def verify_tsilu_vectors(path):
    """TSILU 黄金链自验自洽：生成参考（gen_iter/gen_exp 的定长链）与
    sw/moonarc_isa.silu_f32 独立实现逐行逐元素对拍；FP32 标量层钉住
    NaN/±INF/±0 特例（E4M3 编码无 INF 码，INF 特例只在链级可达）。"""
    import os
    import sys
    d = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(d, "..", "..", "sw"))
    from moonarc_isa.f32math import f32_from_bits, silu_f32
    from moonarc_quant import encode_e4m3 as sw_encode

    def sw_chain(code):
        y = silu_f32(dec_e4m3(code))
        return sw_encode(float(y))

    specials = [
        (0x7FC00000, 0x7F),   # x=NaN  -> 0x7F
        (0x7F800000, 0x7E),   # x=+INF -> e=0 -> q=0.5 -> y=+INF -> 0x7E
        (0xFF800000, 0x7F),   # x=-INF -> e=+INF -> q=0 -> y=NaN -> 0x7F
        (0x00000000, 0x00),   # x=+0   -> 0x00
        (0x80000000, 0x80),   # x=-0   -> 0x80
    ]
    for xb, want in specials:
        got = sw_encode(float(silu_f32(f32_from_bits(xb))))
        assert got == want, f"silu special x=0x{xb:08x}: got 0x{got:02x} want 0x{want:02x}"

    n = 0
    seen = set()
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            a_hex, want_hex = line.split()
            assert len(a_hex) == 128 and len(want_hex) == 128, f"line {n}: bad hex length"
            ta = [int(a_hex[2 * k:2 * k + 2], 16) for k in range(64)]
            want = [int(want_hex[2 * k:2 * k + 2], 16) for k in range(64)]
            got = [sw_chain(c) for c in ta]
            assert got == want, f"line {n}: gen ref vs sw chain mismatch"
            seen.update(ta)
            n += 1
    assert n == 300, f"want 300 lines, got {n}"
    for c in (0x7F, 0xFF, 0x00, 0x80, 0x7E, 0xFE, 0x01, 0x81):
        assert c in seen, f"corner code 0x{c:02x} missing from TSILU vector inputs"
    print("tsilu self-verify OK:", n, "lines x 64 elems, gen ref == sw silu_f32 chain;",
          "specials NaN/±INF/±0 pinned")


if __name__ == "__main__":
    main()
