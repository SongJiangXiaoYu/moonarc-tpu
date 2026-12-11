# -*- coding: utf-8 -*-
"""Moonarc 编译器原型（sw/moonarc_compiler）。

计算图（matmul/add/rmsnorm/softmax/ewmul/scale/silu/mask）-> MTX 指令序列，
最小可用。hw_norms/hw_elem 开关把 rmsnorm/softmax/silu/mask 宿主回退降级为
TRMSNORM/TSOFTMAX/TSILU/TADD 硬件指令。
"""
from .compiler import BASE_ADDR, TILE_BYTES, CompileError, compile_graph

__all__ = ["compile_graph", "CompileError", "BASE_ADDR", "TILE_BYTES"]
