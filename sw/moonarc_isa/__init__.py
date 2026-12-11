# -*- coding: utf-8 -*-
"""Moonarc MTX ISA 模拟器（sw/moonarc_isa）。

按 docs/ISA-Moonarc-v0.1.md（语义零变更）与 docs/ISA-Moonarc-v0.2.md
（CR-2026-001 元素级扩展）实现：
  * 10 条 MTX 指令 TMMACC/TZERO/TCONV/TLOAD/TSTORE/TADD（v0.1）+
    TEWMUL/TRMSNORM/TSOFTMAX/TSCAL（v0.2）的逐指令执行器；
  * 32bit RISC-V 编码（opcode=custom-0=0x0B），非法 funct3/funct7 抛异常；
  * 扁平 32bit 字节地址空间（小端），T tile 连续 64B 行主序；
  * 装载格式 = ISA 文档 §3 的 JSON：program + memory + entry_pc
    （工具链扩展可选键 xregs 初始化标量寄存器，loader 忽略其他未知键）。

语义细则逐字遵守：
  * TMMACC 乘积精确到 FP32，k=0..7 固定顺序 FP32 RNE 累加；
  * TCONV/TADD 用 RNE 舍入到 E4M3、饱和 ±448、NaN->0x7F
    （复用 moonarc_quant 的编解码，逐 bit 一致）；
  * v0.2：§2.1.3 元素级语义 + §2.1.2 FP32 定长超越函数（f32math.py，
    expscale/recip/rsqrt/expf，与 RTL 黄金向量逐 bit 一致）；
  * v0.3（CR-2026-002）：TSILU 逐元素 SiLU（f32math.silu_f32 定长链，
    复用 §2.1.2 expf/recip，FP8_RNE 回写）；
  * tile 基址必须 4B 对齐，否则 AlignmentError。
"""
from .encoding import (
    FUNCT3,
    FUNCT3_FUNCT7_TO_OP,
    OPCODE_MTXX,
    decode_word,
    encode_instruction,
)
from .errors import (
    AlignmentError,
    IllegalInstructionError,
    MemoryAccessError,
    MoonarcISAError,
    ProgramFormatError,
)
from .f32math import expf, expscale, recip, rsqrt, silu_f32
from .memory import Memory
from .simulator import RMSNORM_EPS, Simulator

__all__ = [
    "Simulator",
    "Memory",
    "encode_instruction",
    "decode_word",
    "FUNCT3",
    "FUNCT3_FUNCT7_TO_OP",
    "OPCODE_MTXX",
    "RMSNORM_EPS",
    "expscale",
    "recip",
    "rsqrt",
    "expf",
    "silu_f32",
    "MoonarcISAError",
    "IllegalInstructionError",
    "AlignmentError",
    "MemoryAccessError",
    "ProgramFormatError",
]
