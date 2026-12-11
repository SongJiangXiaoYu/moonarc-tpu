# -*- coding: utf-8 -*-
"""INT8 对称量化 —— 敏感层兜底（校准生态最成熟）。

对称量化：q = clamp(round(x / scale), -127, 127)，scale = absmax / 127。
舍入 RNE 与 FP8/BF16 通路同口径，误差对比才公平。
"""


def _rne_scalar(v: float) -> int:
    """round-to-nearest-even"""
    import math
    i = math.floor(v)
    frac = v - i
    if frac > 0.5 or (frac == 0.5 and (i & 1)):
        i += 1
    return int(i)


def quantize_int8_symmetric(x, scale: float):
    """(值序列, scale) -> int8 列表。scale=0 时全部输出 0。"""
    if scale <= 0.0:
        return [0] * len(x)
    out = []
    for v in x:
        q = _rne_scalar(float(v) / scale)
        if q > 127:
            q = 127
        elif q < -127:
            q = -127
        out.append(q)
    return out
