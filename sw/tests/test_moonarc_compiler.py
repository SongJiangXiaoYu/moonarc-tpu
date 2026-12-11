# -*- coding: utf-8 -*-
"""moonarc_compiler 测试：编译小图 -> sim 执行 vs 算子库 FP32 参考精度对照。

测试输入一律取 E4M3 可精确表示的值（decode(encode(v)) == v），使输入无量化
误差；误差界只覆盖硬件通路舍入，全部由格式理论界推导：
  U = 2^-4（E4M3 RNE 相对误差）、SUB_ABS = 2^-10（次规格化绝对误差）、
  E32 = 2^-24（FP32 机器精度）。
"""
import os
import sys
import unittest

import numpy as np

_SW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SW not in sys.path:
    sys.path.insert(0, _SW)

from moonarc_compiler import CompileError, compile_graph  # noqa: E402
from moonarc_isa import Simulator  # noqa: E402
from moonarc_quant import decode_e4m3, encode_e4m3  # noqa: E402

U = 2.0 ** -4
E32 = 2.0 ** -24
SUB_ABS = 2.0 ** -10


def e4m3_exact(rng, lo, hi, shape):
    """生成恰好可被 E4M3 表示的随机值（正负号随机，幅度 [lo,hi]）。"""
    v = rng.uniform(lo, hi, shape) * rng.choice(np.array([-1.0, 1.0]), size=shape)
    out = np.empty(shape, dtype=np.float64)
    for idx in np.ndindex(shape):
        out[idx] = decode_e4m3(encode_e4m3(float(v[idx])))
    return out


def softmax64(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def run_graph(nodes, inputs):
    image = compile_graph(nodes, inputs)
    sim = Simulator().load(image)
    sim.run()
    return image, sim


def read_tile(sim, addr):
    return sim.read_mem_tile(addr).astype(np.float64)


class TestCompileStructure(unittest.TestCase):
    def test_compile_matmul_program_shape(self):
        rng = np.random.default_rng(60)
        a = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        b = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        image = compile_graph(
            [{"op": "matmul", "inputs": ["A", "B"], "output": "M"}],
            {"A": a, "B": b})
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops, ["TLOAD", "TLOAD", "TZERO", "TMMACC", "TCONV", "TSTORE"])
        self.assertEqual(image["entry_pc"], 0)
        self.assertEqual(image["xregs"], {"x1": 0x1000})
        self.assertEqual(image["addresses"]["A"], 0x1000)
        self.assertEqual(image["addresses"]["B"], 0x1040)
        self.assertEqual(image["addresses"]["M"], 0x1080)

    def test_compile_memory_contains_quantized_inputs(self):
        rng = np.random.default_rng(61)
        a = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        b = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        image = compile_graph(
            [{"op": "matmul", "inputs": ["A", "B"], "output": "M"}],
            {"A": a, "B": b})
        raw = bytes.fromhex(image["memory"]["0x1000"])
        expect = bytes(int(encode_e4m3(float(v))) for v in a.ravel())
        self.assertEqual(raw, expect)

    def test_compile_rejects_bad_shape(self):
        with self.assertRaises(CompileError):
            compile_graph([], {"A": np.zeros((4, 4))})

    def test_compile_rejects_unknown_op_and_tensor(self):
        a = np.zeros((8, 8))
        with self.assertRaises(CompileError):
            compile_graph([{"op": "div", "inputs": ["A", "A"], "output": "B"}], {"A": a})
        with self.assertRaises(CompileError):
            compile_graph([{"op": "add", "inputs": ["A", "Q"], "output": "B"}], {"A": a})


class TestSimVsFP32Reference(unittest.TestCase):
    def test_compile_matmul_sim_vs_fp32_reference(self):
        rng = np.random.default_rng(70)
        a = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        b = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        image, sim = run_graph(
            [{"op": "matmul", "inputs": ["A", "B"], "output": "M"}],
            {"A": a, "B": b})
        got = read_tile(sim, image["addresses"]["M"])
        ref = a @ b
        sum_abs = np.abs(a) @ np.abs(b)
        # 输入精确；TMMACC k=0..7 顺序 FP32 累加 <= 16*E32*sum|ab|；
        # TCONV 输出 RNE <= U*|y_pre| + 2^-10
        pre_err = 16 * E32 * sum_abs
        bound = pre_err + U * (np.abs(ref) + pre_err) + SUB_ABS
        self.assertTrue(np.all(np.abs(got - ref) <= bound))

    def test_compile_add_sim_vs_fp32_reference(self):
        rng = np.random.default_rng(71)
        a = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        b = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        image, sim = run_graph(
            [{"op": "add", "inputs": ["A", "B"], "output": "S"}],
            {"A": a, "B": b})
        got = read_tile(sim, image["addresses"]["S"])
        ref = a + b
        # TADD 内部 FP32 精确（E4M3+E4M3 精确），仅 TCONV RNE 误差
        bound = U * np.abs(ref) + SUB_ABS
        self.assertTrue(np.all(np.abs(got - ref) <= bound))

    def test_compile_rmsnorm_sim_vs_fp32_reference(self):
        rng = np.random.default_rng(72)
        x = e4m3_exact(rng, 0.25, 4.0, (8, 8))
        image, sim = run_graph(
            [{"op": "rmsnorm", "inputs": ["X"], "output": "Y"}], {"X": x})
        got = read_tile(sim, image["addresses"]["Y"])
        ref = x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)
        # 输入精确：f32 rmsnorm 舍入 + TCONV RNE（U*|y| + 2^-10）
        bound = np.abs(ref) * (U + 64 * E32) + SUB_ABS
        self.assertTrue(np.all(np.abs(got - ref) <= bound))

    def test_compile_softmax_sim_vs_fp32_reference(self):
        rng = np.random.default_rng(73)
        x = e4m3_exact(rng, -2.0, 2.0, (8, 8))
        image, sim = run_graph(
            [{"op": "softmax", "inputs": ["S"], "output": "P"}], {"S": x})
        got = read_tile(sim, image["addresses"]["P"])
        ref = softmax64(x)
        # 输入精确：logit 扰动只来自 f32 softmax 计算；输出 TCONV RNE
        eta = 64 * E32 * (1 + np.abs(x).max())
        e2 = np.exp(2 * eta)
        bound = ref * (e2 - 1) + U * ref * e2 + SUB_ABS
        self.assertTrue(np.all(np.abs(got - ref) <= bound))

    def test_compile_full_graph_sim_vs_fp32_reference(self):
        # matmul -> add -> softmax 全链路，逐级误差界传递
        rng = np.random.default_rng(74)
        a = e4m3_exact(rng, 0.03125, 0.125, (8, 8))
        b = e4m3_exact(rng, 0.03125, 0.125, (8, 8))
        d = e4m3_exact(rng, 0.25, 0.5, (8, 8))
        nodes = [
            {"op": "matmul", "inputs": ["A", "B"], "output": "M"},
            {"op": "add", "inputs": ["M", "D"], "output": "S"},
            {"op": "softmax", "inputs": ["S"], "output": "P"},
        ]
        image, sim = run_graph(nodes, {"A": a, "B": b, "D": d})
        got = read_tile(sim, image["addresses"]["P"])

        ref_m = a @ b
        sum_abs = np.abs(a) @ np.abs(b)
        b_m = 16 * E32 * sum_abs                       # TMMACC FP32 累加
        b_mc = b_m + U * (np.abs(ref_m) + b_m) + SUB_ABS  # TCONV(M)
        ref_s = ref_m + d
        b_s = b_mc + U * (np.abs(ref_s) + b_mc) + SUB_ABS  # TADD + TCONV(S)

        ref_p = softmax64(ref_s)
        eps = float(np.max(b_s))                       # softmax logit 扰动界
        e2 = np.exp(2 * eps)
        bound = ref_p * (e2 - 1) + U * ref_p * e2 + SUB_ABS + 64 * E32 * ref_p
        self.assertTrue(np.all(np.abs(got - ref_p) <= bound))


if __name__ == "__main__":
    unittest.main()
