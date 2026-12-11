# -*- coding: utf-8 -*-
"""hw_elem 硬件算子降级测试：silu->TSILU、scale->TSCAL、mask->TADD(#msk)。

覆盖（对应任务口径）：
  1. 降级后程序经 sw/moonarc_isa Simulator 执行，与 f64 numpy 数值参考在
     容差界内一致；
  2. 与未降级路径（宿主回退语义）FP8 级一致——差异位型备案见下；
  3. 既有算子路径（matmul/add/rmsnorm/softmax/ewmul/scale）零变更。

容差界沿用 test_moonarc_compiler.py 的格式理论界：
  U = 2^-4（E4M3 RNE 相对误差）、SUB_ABS = 2^-10（次规格化绝对误差）、
  E32 = 2^-24（FP32 机器精度）。饱和参考一律 clip 到 ±448（E4M3 饱和语义）。

差异位型备案（全 256 个 E4M3 输入码穷举实测）：
  * silu：TSILU 定长链（expf 5 阶 Horner + recip 3 次 Newton，误差 ~2^-19 相对）
    与未降级 FP32/f64 silu 路径的 FP8 输出【零位型差异】——定长算法怪诞不足以
    翻转任何 FP8 RNE 结局。对 f64 值的可见偏差全部来自 FP8 舍入本身，唯一非
    平凡位型是次规格化窗口 |silu(x)| < 2^-10（如 0x81->0x80、0xD1..0xFE->0x80，
    ISA v0.3 测试已备案），两路径完全相同。
  * scale：标量经 E4M3 输入量化（c_q = decode(encode(c))）后两路径逐 bit 一致；
    若与全精度标量宿主路径比较，差异位型 = 标量 E4M3 量化（1/sqrt(8) 实测
    255 个非 NaN 码中 82 个位型不同，偏差界见 test_scale_*_documented），
    非定长链怪诞。
  * mask：加式掩码（TADD + 预置 #msk）与宿主加法语义逐 bit 一致；与引擎
    替换式 causal_mask（moonarc_engine.block）在 x<=0 输入下位型一致，
    x>0 时未来位置 = FP8_RNE(x-448)（差 x，|x|<=320 时 expf 下溢为 0，
    softmax 无泄漏）——差异为加式/替换式语义差，已在 design notes 说明。
"""
import math
import os
import sys
import unittest

import numpy as np

_SW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SW not in sys.path:
    sys.path.insert(0, _SW)

from moonarc_compiler import CompileError, compile_graph  # noqa: E402
from moonarc_compiler.compiler import MASK_FILL, MASK_TILE  # noqa: E402
from moonarc_isa import Simulator  # noqa: E402
from moonarc_isa.errors import MoonarcISAError  # noqa: E402
from moonarc_quant import decode_e4m3, encode_e4m3  # noqa: E402

U = 2.0 ** -4
E32 = 2.0 ** -24
SUB_ABS = 2.0 ** -10
BASE = 0x1000


def e4m3_exact(rng, lo, hi, shape):
    """生成恰好可被 E4M3 表示的随机值（正负号随机，幅度 [lo,hi]）。"""
    v = rng.uniform(lo, hi, shape) * rng.choice(np.array([-1.0, 1.0]), size=shape)
    out = np.empty(shape, dtype=np.float64)
    for idx in np.ndindex(shape):
        out[idx] = decode_e4m3(encode_e4m3(float(v[idx])))
    return out


def silu_f64(x):
    """f64 numpy 数值参考：x * sigmoid(x)。"""
    return np.asarray(x, dtype=np.float64) / (
        1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def host_silu_codes(x):
    """未降级宿主回退路径：moonarc_engine.block.silu（FP32）-> FP8_RNE。"""
    from moonarc_engine.block import silu
    with np.errstate(over="ignore"):      # x<-103 时 exp 上溢 inf -> silu->-0，引擎既有口径
        y = silu(np.asarray(x, dtype=np.float32))
    return np.array([encode_e4m3(float(v)) for v in np.asarray(y).ravel()],
                    dtype=np.uint8).reshape(8, 8)


def causal_mask_f64():
    """预置因果掩码（f64）：对角及以下 0，严格上三角 MASK_FILL。"""
    m = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            if j > i:
                m[i, j] = MASK_FILL
    return m


def run_graph(nodes, inputs, **kw):
    image = compile_graph(nodes, inputs, **kw)
    sim = Simulator().load(image)
    sim.run()
    return image, sim


def read_tile(sim, addr):
    return sim.read_mem_tile(addr).astype(np.float64)


def read_codes(sim, addr):
    return np.frombuffer(sim.memory.read(addr, 64), dtype=np.uint8).reshape(8, 8)


class TestHwElemStructure(unittest.TestCase):
    def test_silu_lowers_to_tsilu(self):
        rng = np.random.default_rng(80)
        x = e4m3_exact(rng, -2.0, 2.0, (8, 8))
        image = compile_graph(
            [{"op": "silu", "inputs": ["X"], "output": "Y"}], {"X": x},
            hw_elem=True)
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops, ["TLOAD", "TSILU", "TSTORE"])
        self.assertEqual(image["program"][1]["args"], ["T1", "T0"])
        # 降级程序可直接经 Simulator 执行
        sim = Simulator().load(image)
        sim.run()
        self.assertEqual(read_codes(sim, image["addresses"]["Y"]).shape, (8, 8))

    def test_silu_default_path_emits_builtin(self):
        x = np.zeros((8, 8))
        image = compile_graph(
            [{"op": "silu", "inputs": ["X"], "output": "Y"}], {"X": x})
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops, ["TLOAD", "BUILTIN", "TSTORE"])
        self.assertEqual(image["program"][1]["args"], ["SILU", "T1", "T0"])
        self.assertNotIn("TSILU", ops)

    def test_mask_lowers_to_tadd_with_preset_tile(self):
        rng = np.random.default_rng(81)
        s = e4m3_exact(rng, -2.0, 2.0, (8, 8))
        image = compile_graph(
            [{"op": "mask", "inputs": ["S"], "output": "M"}], {"S": s},
            hw_elem=True)
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops, ["TLOAD", "TLOAD", "TADD", "TSTORE"])
        self.assertEqual(image["program"][2]["args"], ["T2", "T0", "T1"])
        # 第二个 TLOAD 从预置掩码 tile '#msk' 取数
        msk_off = image["addresses"][MASK_TILE] - BASE
        self.assertEqual(image["program"][1]["args"], ["T1", "x1", msk_off])
        # 预置掩码 tile 内容：对角及以下 0x00，严格上三角 0xFE（-448）
        codes = read_codes(Simulator().load(image), image["addresses"][MASK_TILE])
        for i in range(8):
            for j in range(8):
                self.assertEqual(int(codes[i, j]), 0x00 if j <= i else 0xFE)
        self.assertEqual(encode_e4m3(MASK_FILL), 0xFE)

    def test_mask_default_path_emits_builtin(self):
        s = np.zeros((8, 8))
        image = compile_graph(
            [{"op": "mask", "inputs": ["S"], "output": "M"}], {"S": s})
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops, ["TLOAD", "BUILTIN", "TSTORE"])
        self.assertEqual(image["program"][1]["args"], ["MASK", "T1", "T0"])
        self.assertNotIn("TADD", ops)

    def test_degradation_only_replaces_instruction_stream(self):
        # 降级/未降级 memory 与 addresses 逐字节一致，只有指令流不同
        rng = np.random.default_rng(82)
        x = e4m3_exact(rng, -1.0, 1.0, (8, 8))
        nodes = [
            {"op": "scale", "inputs": ["X"], "output": "S", "scalar": 0.25},
            {"op": "silu", "inputs": ["S"], "output": "A"},
            {"op": "mask", "inputs": ["A"], "output": "M"},
        ]
        img_off = compile_graph(nodes, {"X": x})
        img_on = compile_graph(nodes, {"X": x}, hw_elem=True)
        self.assertEqual(img_on["memory"], img_off["memory"])
        self.assertEqual(img_on["addresses"], img_off["addresses"])
        self.assertNotEqual(img_on["program"], img_off["program"])

    def test_scale_tscal_degradation_unchanged_by_hw_elem(self):
        # scale 的 TSCAL 降级（C 组常数 TZERO+TMMACC 物化）为既有路径，
        # hw_elem 开关不改变其指令流
        rng = np.random.default_rng(83)
        a = e4m3_exact(rng, -2.0, 2.0, (8, 8))
        nodes = [{"op": "scale", "inputs": ["A"], "output": "Y", "scalar": 0.25}]
        img0 = compile_graph(nodes, {"A": a})
        img1 = compile_graph(nodes, {"A": a}, hw_elem=True)
        self.assertEqual(img1["program"], img0["program"])
        ops = [ins["op"] for ins in img0["program"]]
        self.assertEqual(ops, ["TZERO", "TLOAD", "TLOAD", "TMMACC",
                               "TLOAD", "TSCAL", "TSTORE"])

    def test_hw_elem_does_not_change_existing_ops(self):
        rng = np.random.default_rng(84)
        a = e4m3_exact(rng, -1.0, 1.0, (8, 8))
        b = e4m3_exact(rng, -1.0, 1.0, (8, 8))
        cases = [
            [{"op": "matmul", "inputs": ["A", "B"], "output": "O"}],
            [{"op": "add", "inputs": ["A", "B"], "output": "O"}],
            [{"op": "ewmul", "inputs": ["A", "B"], "output": "O"}],
            [{"op": "rmsnorm", "inputs": ["A"], "output": "O"}],
            [{"op": "softmax", "inputs": ["A"], "output": "O"}],
        ]
        for nodes in cases:
            img0 = compile_graph(nodes, {"A": a, "B": b})
            img1 = compile_graph(nodes, {"A": a, "B": b}, hw_elem=True)
            self.assertEqual(img1["program"], img0["program"])
            self.assertEqual(img1["memory"], img0["memory"])

    def test_hw_elem_composes_with_hw_norms(self):
        x = np.zeros((8, 8))
        nodes = [
            {"op": "rmsnorm", "inputs": ["X"], "output": "R"},
            {"op": "silu", "inputs": ["R"], "output": "Y"},
        ]
        image = compile_graph(nodes, {"X": x}, hw_norms=True, hw_elem=True)
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops, ["TLOAD", "TRMSNORM", "TSTORE",
                               "TLOAD", "TSILU", "TSTORE"])

    def test_silu_mask_reject_bad_arity(self):
        x = np.zeros((8, 8))
        for bad in (
            [{"op": "silu", "inputs": ["X", "X"], "output": "Y"}],
            [{"op": "silu", "inputs": [], "output": "Y"}],
            [{"op": "mask", "inputs": ["X", "X"], "output": "Y"}],
        ):
            with self.assertRaises(CompileError):
                compile_graph(bad, {"X": x}, hw_elem=True)

    def test_builtin_silu_mask_are_host_pseudos(self):
        # BUILTIN SILU/MASK 是宿主回退伪指令，不在冻结 sim 名单（SOFTMAX/
        # RMSNORM）内；Simulator 拒绝执行，与宿主回退拍数口径一致
        x = np.zeros((8, 8))
        for node in ({"op": "silu", "inputs": ["X"], "output": "Y"},
                     {"op": "mask", "inputs": ["X"], "output": "Y"}):
            image = compile_graph([node], {"X": x})
            with self.assertRaises(MoonarcISAError):
                Simulator().load(image).run()


class TestSiluDegradation(unittest.TestCase):
    def test_tsilu_sim_vs_f64_reference(self):
        rng = np.random.default_rng(85)
        for lo, hi in ((-4.0, 4.0), (-2.0, 2.0), (0.25, 4.0), (-0.25, 0.25)):
            x = e4m3_exact(rng, lo, hi, (8, 8))
            image, sim = run_graph(
                [{"op": "silu", "inputs": ["X"], "output": "Y"}], {"X": x},
                hw_elem=True)
            got = read_tile(sim, image["addresses"]["Y"])
            ref = silu_f64(x)
            # FP8_RNE 界（次规格化窗口 |y|<2^-10 由 SUB_ABS 覆盖）
            bound = U * np.abs(ref) + SUB_ABS
            self.assertTrue(np.all(np.abs(got - ref) <= bound),
                            f"range ({lo},{hi}) violates f64 bound")

    def test_tsilu_full_e4m3_domain_bit_exact_vs_undegraded(self):
        # 全 256 个 E4M3 码穷举：降级 TSILU 经 Simulator 执行，与未降级路径
        # （FP32 silu -> FP8_RNE）FP8 位型逐 bit 一致——定长算法怪诞（expf
        # Horner + recip Newton）未翻转任何 FP8 结局（差异位型备案见模块注）
        codes = np.array([encode_e4m3(decode_e4m3(c)) for c in range(256)],
                         dtype=np.uint8)  # 0xFF(-NaN) 规范化为 0x7F
        nodes, inputs = [], {}
        for k in range(4):
            tile = np.array([decode_e4m3(int(c)) for c in codes[k * 64:(k + 1) * 64]],
                            dtype=np.float64).reshape(8, 8)
            inputs[f"X{k}"] = tile
            nodes.append({"op": "silu", "inputs": [f"X{k}"],
                          "output": f"Y{k}"})
        image, sim = run_graph(nodes, inputs, hw_elem=True)
        got = np.concatenate([read_codes(sim, image["addresses"][f"Y{k}"]).ravel()
                              for k in range(4)])
        host = np.concatenate([host_silu_codes(inputs[f"X{k}"]).ravel()
                               for k in range(4)])
        # (a) 与未降级宿主路径 FP8 级一致（实测：零差异位型）
        np.testing.assert_array_equal(got, host)
        # (b) 与 f64 参考 -> FP8_RNE 亦逐 bit 一致
        f64_codes = np.array([encode_e4m3(float(v)) for v in
                              silu_f64(np.array([decode_e4m3(int(c)) for c in codes]))],
                             dtype=np.uint8)
        np.testing.assert_array_equal(got, f64_codes)
        # (c) 值级容差界（对 f64 原值）
        ref = np.array([silu_f64(decode_e4m3(int(c))) for c in codes],
                       dtype=np.float64)
        vals = np.array([decode_e4m3(int(c)) for c in got], dtype=np.float64)
        ok = np.isfinite(ref)
        self.assertTrue(np.all(np.abs(vals[ok] - ref[ok])
                               <= U * np.abs(ref[ok]) + SUB_ABS))

    def test_tsilu_special_codes(self):
        # ISA v0.3 §2.1.4 特例（逐 bit 备案位型）
        table = {0x00: 0x00, 0x80: 0x80, 0x7F: 0x7F, 0x7E: 0x7E,
                 0xFE: 0x80, 0x01: 0x01, 0x81: 0x80}
        tile = np.zeros((8, 8), dtype=np.float64)
        expect = np.zeros((8, 8), dtype=np.uint8)
        for idx, (src, dst) in enumerate(table.items()):
            i, j = divmod(idx, 8)
            tile[i, j] = decode_e4m3(src)
            expect[i, j] = dst
        image, sim = run_graph(
            [{"op": "silu", "inputs": ["X"], "output": "Y"}], {"X": tile},
            hw_elem=True)
        got = read_codes(sim, image["addresses"]["Y"])
        for idx, (src, dst) in enumerate(table.items()):
            i, j = divmod(idx, 8)
            self.assertEqual(int(got[i, j]), dst,
                             f"code 0x{src:02X} -> 0x{got[i, j]:02X}, want 0x{dst:02X}")


class TestScaleDegradation(unittest.TestCase):
    def test_scale_sim_vs_f64_reference(self):
        # 1/sqrt(d_head) 缩放（d_head=16 -> 0.25，E4M3 精确）
        rng = np.random.default_rng(86)
        for c in (0.25, 1.5):
            x = e4m3_exact(rng, -4.0, 4.0, (8, 8))
            image, sim = run_graph(
                [{"op": "scale", "inputs": ["X"], "output": "Y", "scalar": c}],
                {"X": x}, hw_elem=True)
            got = read_tile(sim, image["addresses"]["Y"])
            ref = np.clip(x * c, -448.0, 448.0)   # E4M3 饱和参考
            bound = U * np.abs(ref) + SUB_ABS
            self.assertTrue(np.all(np.abs(got - ref) <= bound))

    def test_scale_matches_undegraded_host_bit_exact(self):
        # 未降级宿主回退 = 按编译器口径（标量经 E4M3 输入量化）的逐元素缩放
        rng = np.random.default_rng(87)
        c = 1.5
        c_q = decode_e4m3(encode_e4m3(c))
        self.assertEqual(c_q, c)                  # E4M3 精确标量无量化误差
        x = e4m3_exact(rng, -4.0, 4.0, (8, 8))
        image, sim = run_graph(
            [{"op": "scale", "inputs": ["X"], "output": "Y", "scalar": c}],
            {"X": x}, hw_elem=True)
        got = read_codes(sim, image["addresses"]["Y"])
        host = np.array([encode_e4m3(float(np.float32(np.float32(xi) * np.float32(c_q))))
                         for xi in x.ravel()], dtype=np.uint8).reshape(8, 8)
        np.testing.assert_array_equal(got, host)

    def test_scale_full_precision_scalar_difference_documented(self):
        # c = 1/sqrt(8) 非 E4M3 可表示：差异位型 = 标量 E4M3 量化（编译器口径：
        # 标量与图输入同走 E4M3 量化进 C0[0][0]），非定长链怪诞。
        # 实测全 255 个非 NaN 码中 82 个位型不同（worst 相对偏差 ~ 标量量化
        # 误差 2.77%，次规格化尾部可全消）；与量化标量 c_q 比较则逐 bit 一致。
        rng = np.random.default_rng(88)
        c_full = 1.0 / math.sqrt(8.0)
        c_q = decode_e4m3(encode_e4m3(c_full))
        x = e4m3_exact(rng, -4.0, 4.0, (8, 8))
        image, sim = run_graph(
            [{"op": "scale", "inputs": ["X"], "output": "Y", "scalar": c_full}],
            {"X": x}, hw_elem=True)
        got = read_tile(sim, image["addresses"]["Y"])
        got_codes = read_codes(sim, image["addresses"]["Y"])
        host_q = np.array([encode_e4m3(float(np.float32(np.float32(xi) * np.float32(c_q))))
                           for xi in x.ravel()], dtype=np.uint8).reshape(8, 8)
        np.testing.assert_array_equal(got_codes, host_q)   # 量化口径逐 bit 一致
        host_full = np.array([encode_e4m3(float(np.float32(np.float32(xi) * np.float32(c_full))))
                              for xi in x.ravel()], dtype=np.uint8).reshape(8, 8)
        # 全精度标量路径存在位型差异（备案），但偏差被标量量化误差界住
        self.assertTrue(np.any(got_codes != host_full))
        ref_full = np.clip(x * c_full, -448.0, 448.0)
        bound = (U * np.abs(x * c_full) + SUB_ABS
                 + np.abs(x) * abs(c_q - c_full))
        self.assertTrue(np.all(np.abs(got - ref_full) <= bound))


class TestMaskDegradation(unittest.TestCase):
    def test_mask_sim_vs_f64_reference(self):
        rng = np.random.default_rng(89)
        x = e4m3_exact(rng, -4.0, 4.0, (8, 8))
        image, sim = run_graph(
            [{"op": "mask", "inputs": ["X"], "output": "M"}], {"X": x},
            hw_elem=True)
        got = read_tile(sim, image["addresses"]["M"])
        ref = np.clip(x + causal_mask_f64(), -448.0, 448.0)   # E4M3 饱和参考
        bound = U * np.abs(ref) + SUB_ABS
        self.assertTrue(np.all(np.abs(got - ref) <= bound))

    def test_mask_matches_undegraded_host_bit_exact(self):
        # 未降级宿主回退 = 按同一预置掩码 tile 的 FP32 加法 -> FP8_RNE
        rng = np.random.default_rng(90)
        x = e4m3_exact(rng, -4.0, 4.0, (8, 8))
        image, sim = run_graph(
            [{"op": "mask", "inputs": ["X"], "output": "M"}], {"X": x},
            hw_elem=True)
        got = read_codes(sim, image["addresses"]["M"])
        msk = causal_mask_f64()
        host = np.array(
            [encode_e4m3(float(np.float32(np.float32(xi) + np.float32(mi))))
             for xi, mi in zip(x.ravel(), msk.ravel())],
            dtype=np.uint8).reshape(8, 8)
        np.testing.assert_array_equal(got, host)

    def test_mask_matches_engine_replace_semantics_for_nonpositive(self):
        # x<=0 输入：加式掩码（TADD）== 引擎替换式 causal_mask（饱和把
        # x-448 压回 -448），位型一致
        from moonarc_engine.block import FP8_MASK, causal_mask
        self.assertEqual(FP8_MASK, MASK_FILL)
        rng = np.random.default_rng(91)
        x = -e4m3_exact(rng, 0.0, 4.0, (8, 8))
        image, sim = run_graph(
            [{"op": "mask", "inputs": ["X"], "output": "M"}], {"X": x},
            hw_elem=True)
        got = read_codes(sim, image["addresses"]["M"])
        repl = causal_mask(np.asarray(x, dtype=np.float32), 8, FP8_MASK)
        host = np.array([encode_e4m3(float(v)) for v in repl.ravel()],
                        dtype=np.uint8).reshape(8, 8)
        np.testing.assert_array_equal(got, host)

    def test_masked_entries_exp_underflow_no_softmax_leak(self):
        # x>0 时未来位置输出 FP8_RNE(x-448)（加式语义，与替换式差 x）；
        # |x|<=320 时 expf(输出) 下溢为 0，下游 softmax 无泄漏
        from moonarc_isa.f32math import expf
        rng = np.random.default_rng(92)
        x = e4m3_exact(rng, 0.0, 320.0, (8, 8))
        image, sim = run_graph(
            [{"op": "mask", "inputs": ["X"], "output": "M"}], {"X": x},
            hw_elem=True)
        got = read_tile(sim, image["addresses"]["M"])
        for i in range(8):
            for j in range(8):
                if j > i:
                    self.assertLessEqual(got[i, j], -127.0)
                    self.assertEqual(float(expf(np.float32(got[i, j]))), 0.0)


class TestFullChainHwElem(unittest.TestCase):
    def test_scale_silu_mask_chain_vs_f64(self):
        rng = np.random.default_rng(93)
        x = e4m3_exact(rng, -4.0, 4.0, (8, 8))
        c = 0.25
        nodes = [
            {"op": "scale", "inputs": ["X"], "output": "S", "scalar": c},
            {"op": "silu", "inputs": ["S"], "output": "A"},
            {"op": "mask", "inputs": ["A"], "output": "M"},
        ]
        image, sim = run_graph(nodes, {"X": x}, hw_elem=True)
        ops = [ins["op"] for ins in image["program"]]
        for hw_op in ("TSCAL", "TSILU", "TADD"):
            self.assertIn(hw_op, ops)
        self.assertNotIn("BUILTIN", ops)
        got = read_tile(sim, image["addresses"]["M"])
        # f64 链式参考 + 逐级误差界传递（silu 1.2-Lipschitz）
        ref1 = np.clip(x * c, -448.0, 448.0)
        b1 = U * np.abs(ref1) + SUB_ABS
        ref2 = silu_f64(ref1)
        b2 = U * np.abs(ref2) + SUB_ABS + 1.3 * b1
        ref3 = np.clip(ref2 + causal_mask_f64(), -448.0, 448.0)
        b3 = U * np.abs(ref3) + SUB_ABS + 1.05 * b2
        self.assertTrue(np.all(np.abs(got - ref3) <= b3))

    def test_full_chain_default_path_keeps_builtin(self):
        x = np.zeros((8, 8))
        nodes = [
            {"op": "scale", "inputs": ["X"], "output": "S", "scalar": 0.25},
            {"op": "silu", "inputs": ["S"], "output": "A"},
            {"op": "mask", "inputs": ["A"], "output": "M"},
        ]
        image = compile_graph(nodes, {"X": x})
        ops = [ins["op"] for ins in image["program"]]
        self.assertEqual(ops.count("BUILTIN"), 2)
        self.assertNotIn("TSILU", ops)
        self.assertIn("TSCAL", ops)   # scale 既有降级不变


if __name__ == "__main__":
    unittest.main()
