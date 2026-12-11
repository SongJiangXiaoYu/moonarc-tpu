# -*- coding: utf-8 -*-
"""Moonarc MTX ISA 模拟器（严格按 docs/ISA-Moonarc-v0.1.md 实现）。"""


class MoonarcISAError(Exception):
    """MTX ISA 异常基类（对应 RTL 的 error/trap）。"""


class IllegalInstructionError(MoonarcISAError):
    """非法指令：非法 funct3（110/111 保留）、funct7 != 0、TZERO rs1/rs2 非 0、
    T/C 索引越界、opcode 非 custom-0。"""


class AlignmentError(MoonarcISAError):
    """tile 基址未按 4B 对齐。"""


class MemoryAccessError(MoonarcISAError):
    """访存越界（超出 32bit 扁平地址空间）。"""


class ProgramFormatError(MoonarcISAError):
    """程序装载 JSON 格式错误。"""
