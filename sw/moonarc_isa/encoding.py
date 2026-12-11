# -*- coding: utf-8 -*-
"""MTX 指令的 RISC-V 32bit 编码/解码（opcode = custom-0 = 0x0B）。

字段语义按 ISA 文档 §2：
  TMMACC Cd, Ta, Tb : funct3=000, R-type, rd=Cd(0-3), rs1=Ta(0-7), rs2=Tb(0-7), funct7=0
  TZERO  Cd         : funct3=001, R-type, rd=Cd(0-3), rs1=rs2=0, funct7=0
  TCONV  Td, Cs     : funct3=010, R-type, rd=Td(0-7), rs1=Cs(0-3), funct7=0
  TLOAD  Td, imm(x) : funct3=011, I-type, rd=Td(0-7), rs1=x 基址, imm12 有符号
  TSTORE Ts, imm(x) : funct3=100, S-type, rs2=Ts(0-7), rs1=x 基址, imm12 有符号
  TADD   Td, Ta, Tb : funct3=101, R-type, rd=Td(0-7), rs1/rs2=Ta/Tb(0-7), funct7=0

v0.2（ISA-Moonarc-v0.2.md §2，CR-2026-001）新增：
  TEWMUL   Td, Ta, Tb : funct3=110, funct7=0000000, rd=Td(0-7), rs1=Ta(0-7), rs2=Tb(0-7)
  TRMSNORM Td, Ts     : funct3=110, funct7=0000001, rd=Td(0-7), rs1=Ts(0-7), rs2 忽略
  TSOFTMAX Td, Ts     : funct3=110, funct7=0000010, rd=Td(0-7), rs1=Ts(0-7), rs2 忽略
  TSCAL    Td, Ts, Cs : funct3=111, funct7=0000000, rd=Td(0-7), rs1=Ts(0-7), rs2=Cs(0-3)

v0.3（ISA-Moonarc-v0.3.md §2，CR-2026-002）新增：
  TSILU    Td, Ts     : funct3=111, funct7=0000001, rd=Td(0-7), rs1=Ts(0-7), rs2 忽略=0

funct3=110 的 funct7 其他值、funct3=111 的 funct7 ∉ {0,1}、v0.1 R-type funct7 != 0
→ 抛 IllegalInstructionError；TZERO rs1/rs2 非 0 → 抛异常。
"""
from .errors import IllegalInstructionError

OPCODE_MTXX = 0x0B  # RISC-V custom-0

FUNCT3 = {
    "TMMACC": 0,
    "TZERO": 1,
    "TCONV": 2,
    "TLOAD": 3,
    "TSTORE": 4,
    "TADD": 5,
    "TEWMUL": 6,
    "TRMSNORM": 6,
    "TSOFTMAX": 6,
    "TSCAL": 7,
    "TSILU": 7,
}
# v0.1 六条：funct3 唯一映射（保持旧内容不变）
FUNCT3_TO_OP = {v: k for k, v in FUNCT3.items() if v < 6}

# v0.2/v0.3：(funct3, funct7) -> 助记符（§2：funct3=110/111 以 funct7 区分）
FUNCT3_FUNCT7_TO_OP = {
    (6, 0): "TEWMUL",
    (6, 1): "TRMSNORM",
    (6, 2): "TSOFTMAX",
    (7, 0): "TSCAL",
    (7, 1): "TSILU",
}

R_TYPE_OPS = ("TMMACC", "TZERO", "TCONV", "TADD")
TWO_T_OPS = ("TRMSNORM", "TSOFTMAX", "TSILU")   # rd=Td, rs1=Ts, rs2 忽略
# 每条 (funct3=110/111) 元素级指令的 funct7 编码
_ELEM_OP_FUNCT7 = {"TEWMUL": 0, "TRMSNORM": 1, "TSOFTMAX": 2, "TSCAL": 0, "TSILU": 1}

T_REG_COUNT = 8   # T0-T7
C_REG_COUNT = 4   # C0-C3
X_REG_COUNT = 32  # x0-x31

IMM12_MIN = -2048
IMM12_MAX = 2047


def parse_t_index(name):
    return _parse_index(name, "T", T_REG_COUNT)


def parse_c_index(name):
    return _parse_index(name, "C", C_REG_COUNT)


def parse_x_index(name):
    return _parse_index(name, "x", X_REG_COUNT)


def _parse_index(name, prefix, count):
    if not isinstance(name, str) or not name.startswith(prefix):
        raise ValueError(f"bad register name: {name!r}")
    tail = name[len(prefix):]
    if not tail.isdigit():
        raise ValueError(f"bad register name: {name!r}")
    idx = int(tail)
    if not 0 <= idx < count:
        raise ValueError(f"register index out of range: {name!r}")
    return idx


def _check_imm12(imm):
    imm = int(imm)
    if not IMM12_MIN <= imm <= IMM12_MAX:
        raise ValueError(f"imm12 out of range: {imm}")
    return imm


def _pack_r(funct7, rs2, rs1, funct3, rd):
    return ((funct7 & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) \
        | ((funct3 & 0x7) << 12) | ((rd & 0x1F) << 7) | OPCODE_MTXX


def _pack_i(imm, rs1, funct3, rd):
    return ((imm & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) | ((funct3 & 0x7) << 12) \
        | ((rd & 0x1F) << 7) | OPCODE_MTXX


def _pack_s(imm, rs2, rs1, funct3):
    imm &= 0xFFF
    return (((imm >> 5) & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) \
        | ((funct3 & 0x7) << 12) | ((imm & 0x1F) << 7) | OPCODE_MTXX


def encode_instruction(op, args):
    """把 {"op","args"} 形式的指令编码为 32bit 机器字。"""
    if not isinstance(op, str):
        raise ValueError(f"bad op: {op!r}")
    op = op.upper()
    args = list(args)
    if op not in FUNCT3:
        raise ValueError(f"unknown op: {op!r}")
    f3 = FUNCT3[op]

    if op == "TMMACC":
        if len(args) != 3:
            raise ValueError("TMMACC args: [Cd, Ta, Tb]")
        rd = parse_c_index(args[0])
        rs1 = parse_t_index(args[1])
        rs2 = parse_t_index(args[2])
        return _pack_r(0, rs2, rs1, f3, rd)

    if op == "TZERO":
        if len(args) != 1:
            raise ValueError("TZERO args: [Cd]")
        rd = parse_c_index(args[0])
        return _pack_r(0, 0, 0, f3, rd)

    if op == "TCONV":
        if len(args) != 2:
            raise ValueError("TCONV args: [Td, Cs]")
        rd = parse_t_index(args[0])
        rs1 = parse_c_index(args[1])
        return _pack_r(0, 0, rs1, f3, rd)

    if op == "TLOAD":
        if len(args) != 3:
            raise ValueError("TLOAD args: [Td, xBase, imm]")
        rd = parse_t_index(args[0])
        rs1 = parse_x_index(args[1])
        imm = _check_imm12(args[2])
        return _pack_i(imm, rs1, f3, rd)

    if op == "TSTORE":
        if len(args) != 3:
            raise ValueError("TSTORE args: [Ts, xBase, imm]")
        rs2 = parse_t_index(args[0])
        rs1 = parse_x_index(args[1])
        imm = _check_imm12(args[2])
        return _pack_s(imm, rs2, rs1, f3)

    if op == "TEWMUL":
        if len(args) != 3:
            raise ValueError("TEWMUL args: [Td, Ta, Tb]")
        rd = parse_t_index(args[0])
        rs1 = parse_t_index(args[1])
        rs2 = parse_t_index(args[2])
        return _pack_r(0, rs2, rs1, f3, rd)

    if op in TWO_T_OPS:  # TRMSNORM / TSOFTMAX / TSILU
        if len(args) != 2:
            raise ValueError(f"{op} args: [Td, Ts]")
        rd = parse_t_index(args[0])
        rs1 = parse_t_index(args[1])
        return _pack_r(_ELEM_OP_FUNCT7[op], 0, rs1, f3, rd)   # rs2 忽略，编码固定 0

    if op == "TSCAL":
        if len(args) != 3:
            raise ValueError("TSCAL args: [Td, Ts, Cs]")
        rd = parse_t_index(args[0])
        rs1 = parse_t_index(args[1])
        rs2 = parse_c_index(args[2])
        return _pack_r(0, rs2, rs1, f3, rd)

    # TADD
    if len(args) != 3:
        raise ValueError("TADD args: [Td, Ta, Tb]")
    rd = parse_t_index(args[0])
    rs1 = parse_t_index(args[1])
    rs2 = parse_t_index(args[2])
    return _pack_r(0, rs2, rs1, f3, rd)


def _sign_ext12(v):
    return v - 0x1000 if v & 0x800 else v


def decode_word(word):
    """32bit 机器字 -> (助记符, args)。非法编码抛 IllegalInstructionError。"""
    word = int(word) & 0xFFFFFFFF
    opcode = word & 0x7F
    if opcode != OPCODE_MTXX:
        raise IllegalInstructionError(f"bad opcode 0x{opcode:02x} (want custom-0 0x0B)")
    funct3 = (word >> 12) & 0x7
    rd = (word >> 7) & 0x1F
    rs1 = (word >> 15) & 0x1F
    rs2 = (word >> 20) & 0x1F
    funct7 = (word >> 25) & 0x7F

    if funct3 in (6, 7):
        # v0.2/v0.3 元素级指令：funct3=110 以 funct7 区分 TEWMUL/TRMSNORM/TSOFTMAX，
        # funct3=111 以 funct7 区分 TSCAL(0)/TSILU(1)；其余 funct7 非法（trap）。
        op = FUNCT3_FUNCT7_TO_OP.get((funct3, funct7))
        if op is None:
            raise IllegalInstructionError(
                f"illegal funct7={funct7} for funct3={funct3} (v0.2 dispatch)")
    elif funct3 in FUNCT3_TO_OP:
        op = FUNCT3_TO_OP[funct3]
    else:
        raise IllegalInstructionError(f"illegal funct3={funct3}")

    if op in R_TYPE_OPS and funct7 != 0:
        raise IllegalInstructionError(f"{op}: funct7={funct7} must be 0")

    if op == "TMMACC":
        if rd >= C_REG_COUNT:
            raise IllegalInstructionError(f"TMMACC: Cd index {rd} out of range 0-3")
        if rs1 >= T_REG_COUNT or rs2 >= T_REG_COUNT:
            raise IllegalInstructionError(f"TMMACC: T index out of range 0-7")
        return op, [f"C{rd}", f"T{rs1}", f"T{rs2}"]

    if op == "TZERO":
        if rs1 != 0 or rs2 != 0:
            raise IllegalInstructionError("TZERO: rs1 and rs2 must be 0")
        if rd >= C_REG_COUNT:
            raise IllegalInstructionError(f"TZERO: Cd index {rd} out of range 0-3")
        return op, [f"C{rd}"]

    if op == "TCONV":
        if rd >= T_REG_COUNT:
            raise IllegalInstructionError(f"TCONV: Td index {rd} out of range 0-7")
        if rs1 >= C_REG_COUNT:
            raise IllegalInstructionError(f"TCONV: Cs index {rs1} out of range 0-3")
        return op, [f"T{rd}", f"C{rs1}"]

    if op == "TLOAD":
        if rd >= T_REG_COUNT:
            raise IllegalInstructionError(f"TLOAD: Td index {rd} out of range 0-7")
        imm = _sign_ext12((word >> 20) & 0xFFF)
        return op, [f"T{rd}", f"x{rs1}", imm]

    if op == "TSTORE":
        if rs2 >= T_REG_COUNT:
            raise IllegalInstructionError(f"TSTORE: Ts index {rs2} out of range 0-7")
        imm = _sign_ext12((((word >> 25) & 0x7F) << 5) | ((word >> 7) & 0x1F))
        return op, [f"T{rs2}", f"x{rs1}", imm]

    if op == "TEWMUL":
        if rd >= T_REG_COUNT or rs1 >= T_REG_COUNT or rs2 >= T_REG_COUNT:
            raise IllegalInstructionError("TEWMUL: T index out of range 0-7")
        return op, [f"T{rd}", f"T{rs1}", f"T{rs2}"]

    if op in TWO_T_OPS:  # TRMSNORM / TSOFTMAX / TSILU
        if rd >= T_REG_COUNT or rs1 >= T_REG_COUNT:
            raise IllegalInstructionError(f"{op}: T index out of range 0-7")
        return op, [f"T{rd}", f"T{rs1}"]   # rs2 忽略

    if op == "TSCAL":
        if rd >= T_REG_COUNT or rs1 >= T_REG_COUNT:
            raise IllegalInstructionError("TSCAL: T index out of range 0-7")
        if rs2 >= C_REG_COUNT:
            raise IllegalInstructionError(f"TSCAL: Cs index {rs2} out of range 0-3")
        return op, [f"T{rd}", f"T{rs1}", f"C{rs2}"]

    # TADD
    if rd >= T_REG_COUNT or rs1 >= T_REG_COUNT or rs2 >= T_REG_COUNT:
        raise IllegalInstructionError("TADD: T index out of range 0-7")
    return op, [f"T{rd}", f"T{rs1}", f"T{rs2}"]
