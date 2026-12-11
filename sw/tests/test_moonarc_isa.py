# -*- coding: utf-8 -*-
"""moonarc_isa 模拟器单元测试：逐指令语义 + 非法编码 trap + 内存模型。

覆盖 ISA 文档 §2.1 语义细则：TMMACC 乘积精确 FP32 / k=0..7 固定顺序累加、
TCONV/TADD RNE 舍入 + 饱和 ±448 + NaN->0x7F、非法 funct3/funct7 抛异常、
4B 对齐检查、§3 装载格式。
"""
import os
import sys
import unittest

import numpy as np

_SW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SW not in sys.path:
    sys.path.insert(0, _SW)

from moonarc_isa import (  # noqa: E402
    OPCODE_MTXX,
    AlignmentError,
    IllegalInstructionError,
    MoonarcISAError,
    ProgramFormatError,
    Simulator,
    decode_word,
    encode_instruction,
)
from moonarc_quant import decode_e4m3  # noqa: E402

U = 2.0 ** -4
E32 = 2.0 ** -24
SUB_ABS = 2.0 ** -10


def make_sim(program, memory=None, xregs=None, entry_pc=0):
    img = {"program": program, "memory": memory or {}, "entry_pc": entry_pc}
    if xregs:
        img["xregs"] = xregs
    return Simulator().load(img)


def codes_to_f64(codes):
    return np.array([[decode_e4m3(int(codes[i, j])) for j in range(8)]
                     for i in range(8)], dtype=np.float64)


class TestEncoding(unittest.TestCase):
    def test_encode_decode_roundtrip_all_six(self):
        cases = [
            ("TMMACC", ["C3", "T7", "T2"]),
            ("TZERO", ["C1"]),
            ("TCONV", ["T5", "C2"]),
            ("TLOAD", ["T0", "x1", 0]),
            ("TLOAD", ["T4", "x31", -2048]),
            ("TSTORE", ["T6", "x2", 2047]),
            ("TADD", ["T3", "T1", "T7"]),
        ]
        for op, args in cases:
            word = encode_instruction(op, args)
            op2, args2 = decode_word(word)
            self.assertEqual(op2, op)
            self.assertEqual(args2, args)

    def test_encode_rejects_bad_args(self):
        with self.assertRaises(ValueError):
            encode_instruction("TMMACC", ["C9", "T0", "T1"])   # C 索引越界
        with self.assertRaises(ValueError):
            encode_instruction("TLOAD", ["T0", "x32", 0])      # x 索引越界
        with self.assertRaises(ValueError):
            encode_instruction("TLOAD", ["T0", "x1", 2048])    # imm12 越界
        with self.assertRaises(ValueError):
            encode_instruction("TADD", ["T8", "T0", "T1"])     # T 索引越界

    def test_decode_rejects_bad_opcode(self):
        with self.assertRaises(IllegalInstructionError):
            decode_word(0x00000013)  # ADDI，非 custom-0

    def test_illegal_funct7_on_v02_ops_raises(self):
        # v0.2（CR-2026-001）：funct3=110/111 已定义 TEWMUL/TRMSNORM/TSOFTMAX/TSCAL，
        # 非法编码改为「funct7 区分位之外的值」-> trap（ISA-Moonarc-v0.2.md §2）
        sim = make_sim([])
        for f3 in (6, 7):
            for f7 in (3, 4, 127):   # funct3=110 仅 funct7=0/1/2 合法
                word = OPCODE_MTXX | (f7 << 25) | (f3 << 12)
                with self.assertRaises(IllegalInstructionError):
                    sim.execute_word(word)
        for f7 in (2, 3, 4):       # funct3=111 仅 funct7=0/1 合法
            # （v0.3 CR-2026-002：funct7=1 = TSILU；0 = TSCAL）
            word = OPCODE_MTXX | (f7 << 25) | (7 << 12)
            with self.assertRaises(IllegalInstructionError):
                sim.execute_word(word)

    def test_illegal_funct7_raises(self):
        sim = make_sim([])
        word = encode_instruction("TADD", ["T0", "T1", "T2"]) | (1 << 25)
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)

    def test_tzero_nonzero_rs_fields_raise(self):
        sim = make_sim([])
        word = encode_instruction("TZERO", ["C0"]) | (1 << 15)  # rs1=1 非法
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)

    def test_tmmacc_invalid_c_index_raises(self):
        sim = make_sim([])
        word = encode_instruction("TMMACC", ["C3", "T0", "T1"])
        word = (word & ~0xF80) | (4 << 7)  # rd=4 -> Cd 越界
        with self.assertRaises(IllegalInstructionError):
            sim.execute_word(word)


class TestInstructionSemantics(unittest.TestCase):
    def test_tzero_clears_accumulator(self):
        sim = make_sim([])
        sim.C[1] = np.full((8, 8), 3.5, dtype=np.float32)
        sim.execute_word(encode_instruction("TZERO", ["C1"]))
        self.assertTrue(np.all(sim.C[1] == 0.0))
        self.assertEqual(sim.C[1].dtype, np.float32)

    def test_tmmacc_identity_exact(self):
        sim = make_sim([])
        eye = np.zeros((8, 8), dtype=np.uint8)
        np.fill_diagonal(eye, 0x38)  # 1.0
        b_codes = (np.arange(64).reshape(8, 8) & 0x7F).astype(np.uint8)
        sim.T[0] = eye
        sim.T[1] = b_codes
        sim.execute_word(encode_instruction("TZERO", ["C0"]))
        sim.execute_word(encode_instruction("TMMACC", ["C0", "T0", "T1"]))
        expected = codes_to_f64(b_codes).astype(np.float32)
        np.testing.assert_array_equal(sim.C[0], expected)

    def test_tmmacc_matches_fixed_k_order_reference(self):
        # 乘积精确 FP32、k=0..7 固定顺序 FP32 RNE 累加 -> 与逐 k 参考循环逐 bit 一致
        rng = np.random.default_rng(40)
        a_codes = rng.integers(0, 127, (8, 8)).astype(np.uint8)  # 无 NaN 码
        b_codes = rng.integers(0, 127, (8, 8)).astype(np.uint8)
        sim = make_sim([])
        sim.T[0] = a_codes
        sim.T[1] = b_codes
        sim.execute_word(encode_instruction("TZERO", ["C0"]))
        sim.execute_word(encode_instruction("TMMACC", ["C0", "T0", "T1"]))

        a = codes_to_f64(a_codes).astype(np.float32)
        b = codes_to_f64(b_codes).astype(np.float32)
        acc = np.zeros((8, 8), dtype=np.float32)
        for k in range(8):
            acc = np.float32(acc + np.float32(a[:, [k]] * b[[k], :]))
        self.assertTrue(np.array_equal(sim.C[0].view(np.uint32), acc.view(np.uint32)))

    def test_tmmacc_accumulates_across_calls(self):
        sim = make_sim([])
        eye = np.zeros((8, 8), dtype=np.uint8)
        np.fill_diagonal(eye, 0x38)
        b_codes = (np.arange(64).reshape(8, 8) & 0x7F).astype(np.uint8)
        sim.T[0] = eye
        sim.T[1] = b_codes
        sim.execute_word(encode_instruction("TZERO", ["C0"]))
        sim.execute_word(encode_instruction("TMMACC", ["C0", "T0", "T1"]))
        sim.execute_word(encode_instruction("TMMACC", ["C0", "T0", "T1"]))
        expected = (2.0 * codes_to_f64(b_codes)).astype(np.float32)
        np.testing.assert_array_equal(sim.C[0], expected)

    def test_tconv_rne_tie_to_even(self):
        sim = make_sim([])
        vals = [1.0625, 1.1875, -1.0625, 0.0, 0.0, 0.0, 0.0, 0.0]
        sim.C[2] = np.array([vals] + [[0.0] * 8] * 7, dtype=np.float32)
        sim.execute_word(encode_instruction("TCONV", ["T3", "C2"]))
        # 1.0625 是 1.0(0x38)/1.125(0x39) 中点 -> 舍入到偶数尾数 0x38
        # 1.1875 是 1.125(0x39)/1.25(0x3A) 中点 -> 舍入到偶数尾数 0x3A
        self.assertEqual(int(sim.T[3][0, 0]), 0x38)
        self.assertEqual(int(sim.T[3][0, 1]), 0x3A)
        self.assertEqual(int(sim.T[3][0, 2]), 0xB8)  # 负数同理
        self.assertEqual(int(sim.T[3][0, 3]), 0x00)

    def test_tconv_saturates_and_nan(self):
        sim = make_sim([])
        vals = [500.0, -500.0, float("inf"), float("-inf"), float("nan"), 448.0, -448.0, 0.0]
        sim.C[1] = np.array([vals] + [[0.0] * 8] * 7, dtype=np.float32)
        sim.execute_word(encode_instruction("TCONV", ["T0", "C1"]))
        got = [int(sim.T[0][0, j]) for j in range(8)]
        self.assertEqual(got, [0x7E, 0xFE, 0x7E, 0xFE, 0x7F, 0x7E, 0xFE, 0x00])

    def test_tload_reads_row_major_tile(self):
        sim = make_sim([{"op": "TLOAD", "args": ["T2", "x1", 0]}],
                       xregs={"x1": 0x1000})
        sim.memory.write(0x1000, bytes(range(64)))
        sim.run()
        expected = np.arange(64, dtype=np.uint8).reshape(8, 8)
        np.testing.assert_array_equal(sim.T[2], expected)

    def test_tstore_roundtrip(self):
        sim = make_sim([
            {"op": "TSTORE", "args": ["T0", "x1", 64]},
            {"op": "TLOAD", "args": ["T5", "x1", 64]},
        ], xregs={"x1": 0x1000})
        codes = (np.arange(64).reshape(8, 8) & 0x7F).astype(np.uint8)
        sim.T[0] = codes
        sim.run()
        np.testing.assert_array_equal(sim.T[5], codes)

    def test_tadd_basic(self):
        sim = make_sim([])
        sim.T[1] = np.full((8, 8), 0x38, dtype=np.uint8)  # 1.0
        sim.T[2] = np.full((8, 8), 0x40, dtype=np.uint8)  # 2.0
        sim.execute_word(encode_instruction("TADD", ["T3", "T1", "T2"]))
        self.assertTrue(np.all(sim.T[3] == 0x44))  # 3.0

    def test_tadd_saturates_and_nan(self):
        sim = make_sim([])
        sim.T[4] = np.zeros((8, 8), dtype=np.uint8)
        sim.T[5] = np.zeros((8, 8), dtype=np.uint8)
        sim.T[4][0, 0], sim.T[5][0, 0] = 0x7E, 0x7E  # 448 + 448 = 896 -> 饱和 448
        sim.T[4][0, 1], sim.T[5][0, 1] = 0x7F, 0x38  # NaN + 1.0 -> 0x7F
        sim.T[4][0, 2], sim.T[5][0, 2] = 0x38, 0xFF  # 1.0 + (-NaN) -> 0x7F
        sim.execute_word(encode_instruction("TADD", ["T0", "T4", "T5"]))
        self.assertEqual(int(sim.T[0][0, 0]), 0x7E)
        self.assertEqual(int(sim.T[0][0, 1]), 0x7F)
        self.assertEqual(int(sim.T[0][0, 2]), 0x7F)


class TestTrapsAndMemory(unittest.TestCase):
    def test_misaligned_tload_raises(self):
        sim = make_sim([{"op": "TLOAD", "args": ["T0", "x1", 2]}],
                       xregs={"x1": 0x1000})
        with self.assertRaises(AlignmentError):
            sim.run()

    def test_misaligned_tstore_raises(self):
        sim = make_sim([{"op": "TSTORE", "args": ["T0", "x1", 1]}],
                       xregs={"x1": 0x1000})
        with self.assertRaises(AlignmentError):
            sim.run()

    def test_x0_hardwired_zero(self):
        sim = make_sim([{"op": "TLOAD", "args": ["T0", "x0", 0]}],
                       xregs={"x0": 4096})
        self.assertEqual(sim.x[0], 0)
        sim.memory.write(0, bytes([7] * 64))
        sim.run()
        self.assertTrue(np.all(sim.T[0] == 7))

    def test_entry_pc_honored(self):
        sim = make_sim(
            [{"op": "TZERO", "args": ["C0"]}, {"op": "TZERO", "args": ["C1"]}],
            entry_pc=1)
        sim.C[0][:] = 3.0
        sim.run()
        self.assertTrue(np.all(sim.C[0] == 3.0))  # 第 0 条被跳过
        self.assertTrue(np.all(sim.C[1] == 0.0))

    def test_program_format_error_missing_keys(self):
        with self.assertRaises(ProgramFormatError):
            Simulator().load({"program": []})
        with self.assertRaises(ProgramFormatError):
            Simulator().load({"program": [], "memory": {}, "entry_pc": 5})


class TestBuiltins(unittest.TestCase):
    def test_builtin_softmax_rowwise(self):
        rng = np.random.default_rng(50)
        codes = rng.integers(0, 127, (8, 8)).astype(np.uint8)  # 无 NaN 码
        sim = make_sim([{"op": "BUILTIN", "args": ["SOFTMAX", "T1", "T0"]}])
        sim.T[0] = codes
        sim.run()
        x = codes_to_f64(codes)
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        p_ref = e / e.sum(axis=-1, keepdims=True)
        got = codes_to_f64(sim.T[1])
        # 输入精确（无量化误差），误差只来自 f32 softmax 计算 + 输出 RNE 到 E4M3：
        # p̂/p ∈ [e^-2η, e^2η]，η = f32 计算 logit 扰动界；输出量化 <= U*p̂ + 2^-10
        eta = 64 * E32 * (1 + np.abs(x).max())
        e2 = np.exp(2 * eta)
        bound = p_ref * (e2 - 1) + U * p_ref * e2 + SUB_ABS
        self.assertTrue(np.all(np.abs(got - p_ref) <= bound))

    def test_builtin_rmsnorm_rowwise(self):
        rng = np.random.default_rng(51)
        codes = rng.integers(0, 127, (8, 8)).astype(np.uint8)
        sim = make_sim([{"op": "BUILTIN", "args": ["RMSNORM", "T1", "T0"]}])
        sim.T[0] = codes
        sim.run()
        x = codes_to_f64(codes)
        y_ref = x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)
        got = codes_to_f64(sim.T[1])
        # 输入精确：f32 rmsnorm 舍入 <= 64*E32 相对 + 输出 RNE 到 E4M3 <= U*|y| + 2^-10
        bound = np.abs(y_ref) * (U + 64 * E32) + SUB_ABS
        self.assertTrue(np.all(np.abs(got - y_ref) <= bound))

    def test_builtin_unknown_raises(self):
        sim = make_sim([{"op": "BUILTIN", "args": ["FOO", "T1", "T0"]}])
        with self.assertRaises(MoonarcISAError):
            sim.run()


if __name__ == "__main__":
    unittest.main()
