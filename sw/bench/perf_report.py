# -*- coding: utf-8 -*-
"""Moonarc TPU 性能推算报告：纯指令计数 + 周期模型，不跑 RTL、不跑 ISA 仿真。

数据来源与口径（全部取自仓库既有契约，不做任何测量/仿真）：
  * 指令计数：moonarc_compiler.compile_graph 对 transformer block 的 6 个
    子图（A–F，与 moonarc_engine.mtx_backend 的子图逐条一致）真实发射的指令流；
  * 执行拍数：rtl/core_top.v 主 FSM 契约 —— TZERO 1 拍（S_ZERO）、TCONV 发射 64
    + 排空 1（65 拍）、TADD 发射 64 + 排空 2（66 拍）、TLOAD 16×32bit 读节拍
    （16 拍，mem_ready=1）、TSTORE 16 beat × 2 相位（s_ph 0=发读地址/1=req，
    32 拍）；TMMACC 512 拍（rtl/mac_seq.v "busy=512 拍" 外部契约，tb_mac_seq
    断言原样通过，docs/ISA-Moonarc-v0.1.md §5「顺序 MAC 引擎」）；
  * 发射拍数：每条指令 S_IDLE 接受 1 拍（core_top.v instr_ready 握手）；
  * 频率口径：FPGA 6.25MHz 运行 / 布线实测 Fmax 9.58MHz
    （docs/G2-FPGA报告-v0.1.md）、ASIC 目标 100MHz（docs/G1-综合报告-v0.2.md，
    结构已达 ≥100MHz 量级）；
  * BUILTIN(SOFTMAX/RMSNORM) 与宿主回退（1/sqrt(d_head) 缩放、因果掩码、silu）
    v0.1 无硬件指令（ISA 冻结，funct3 110/111 留给 v0.2），按标量 FP32 单元
    模型折算：1 op/拍，exp/recip/rsqrt 各 16 拍（迭代实现口径）；
  * CPU 参考基线为纯计算受限口径（16 FLOP/拍 @3GHz = AVX2 8-lane FMA ×2），
    不含访存/调度开销，偏乐观，仅作对比锚点；FP8 路径按 fake-quant 额外
    1.25× 开销折算（CPU 无 FP8 单元）；
  * v0.3 实测口径（清晰标注为规划假设，非契约）：TMMACC 换 8×8 脉动阵列
    8 拍、内建算子硬件化 64 拍/tile，其余契约不变。

工作负载（与 moonarc_engine.block 的 block 语义一致，d_model = d_ff = 8）：
  * prefill：1 个 block 前向，s 个 token（1 <= s <= 8，tile 对齐）；
  * decode：KV cache 自回归 1 步（cache 长度 t，单 query token）。
每个工作负载的 MTX 指令流固定 65 条（tile 粒度），有效 MAC 按真实形状计。

确定性：无时间戳、无随机数，同参数重跑输出逐字节一致。
输出：性能对比表打印到 stdout，并写 sw/bench/perf_report.md（内容相同）。
"""
import os
import sys

# 直接运行（python sw/bench/perf_report.py）时把 sw/ 加进导入路径
_SW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SW_DIR not in sys.path:
    sys.path.insert(0, _SW_DIR)

import numpy as np

from moonarc_compiler import compile_graph
from moonarc_engine import MATMULS_PER_BLOCK

SCHEMA = "moonarc-perf-v0.1"
TILE = 8                      # 8x8 tile
TILE_MACS = 512               # 每条 TMMACC：8x8x8 = 512 MAC（ISA §2.1）
D_MODEL = 8

# ---------------------------------------------------------------- 指令执行拍数
# 出处：rtl/core_top.v 主 FSM（见模块 docstring）；不含发射拍（每条指令 1 拍）。
EXEC_CYCLES_V01 = {
    "TMMACC": 512,            # mac_seq busy=512 拍契约
    "TZERO": 1,               # S_ZERO：1 拍清零整个 C tile
    "TCONV": 65,              # S_CONV：发射 64 + 排空 1
    "TADD": 66,               # S_ADD：发射 64 + 排空 2
    "TLOAD": 16,              # 16×32bit 读节拍（mem_ready=1）
    "TSTORE": 32,             # 16 beat × 2 相位（s_ph）
}
# v0.3 起 512bit tile 级访存（CR-2026-002 备案）：TLOAD 1 拍、TSTORE 2 拍（实测）
EXEC_CYCLES_MEM512 = {"TLOAD": 1, "TSTORE": 2}
ISSUE_CYCLES = 1              # S_IDLE 发射握手

# ---------------------------------------------------------------- 标量回退模型
# v0.1 无硬件的算子按标量 FP32 单元折算：1 op/拍，特殊 op 各 SPECIAL_CYCLES 拍。
SPECIAL_CYCLES = 16           # exp / recip / rsqrt（迭代实现口径）


def scalar_row_cycles():
    """每真实 token 行（8 列）的宿主回退拍数（silu + 缩放 + 掩码）。

    rmsnorm/softmax 不在此列——它们是 BUILTIN 伪指令，拍数已计入指令模型。
    逐算子 op 计数（n = TILE = 8）：
      silu 行    = 3n 算术（-x、1+e、x·σ） + n exp + n recip
      缩放 行    = n mul（1/sqrt(d_head) 为每 tile 一次 rsqrt，单列）
      掩码 行    = n 次写
    """
    n = TILE
    silu_row = 3 * n + 2 * n * SPECIAL_CYCLES
    scale_row = n
    mask_row = n
    return silu_row + scale_row + mask_row


def scalar_fallback_cycles(real_rows):
    """宿主/标量回退总拍数：按真实 token 行数缩放（padding 行 don't-care 不计）。"""
    return scalar_row_cycles() * real_rows + SPECIAL_CYCLES   # +每 tile 一次 rsqrt


# ---------------------------------------------------------------- 子图定义
# 与 moonarc_engine.mtx_backend.mtx_block_forward / decode_with_cache 的
# 子图 A–F 逐条一致（decode 步结构相同）。
SUBGRAPHS = [
    ("A", [{"op": "rmsnorm", "inputs": ["x"], "output": "h"},
           {"op": "matmul", "inputs": ["h", "Wq"], "output": "q"},
           {"op": "matmul", "inputs": ["h", "Wk"], "output": "k"},
           {"op": "matmul", "inputs": ["h", "Wv"], "output": "v"}],
     {"x", "Wq", "Wk", "Wv"}),
    ("B", [{"op": "matmul", "inputs": ["q", "kT"], "output": "scores_qk"}],
     {"q", "kT"}),
    ("C", [{"op": "softmax", "inputs": ["scores"], "output": "attn"}],
     {"scores"}),
    ("D", [{"op": "matmul", "inputs": ["attn", "v"], "output": "ctx"},
           {"op": "matmul", "inputs": ["ctx", "Wo"], "output": "a"}],
     {"attn", "v", "Wo"}),
    ("E", [{"op": "add", "inputs": ["x", "a"], "output": "x2"},
           {"op": "rmsnorm", "inputs": ["x2"], "output": "h2"},
           {"op": "matmul", "inputs": ["h2", "W1"], "output": "f1"}],
     {"x", "a", "W1"}),
    ("F", [{"op": "matmul", "inputs": ["g", "W2"], "output": "f2"},
           {"op": "add", "inputs": ["x2", "f2"], "output": "out"}],
     {"g", "W2", "x2"}),
]

INSTR_ORDER = ["TLOAD", "TSTORE", "TZERO", "TMMACC", "TCONV", "TADD",
               "BUILTIN:RMSNORM", "BUILTIN:SOFTMAX"]


def count_instructions():
    """用真实编译器发射 6 个子图，返回 {指令: 条数}（BUILTIN 按名称细分）。

    输入 tile 全零即可（只计数不执行）；counts 与张量数值无关。
    """
    counts = {op: 0 for op in INSTR_ORDER}
    for _name, nodes, inputs in SUBGRAPHS:
        image = compile_graph(
            nodes, {k: np.zeros((TILE, TILE)) for k in inputs})
        for item in image["program"]:
            op = item["op"]
            if op.upper() == "BUILTIN":
                op = "BUILTIN:%s" % str(item["args"][0]).upper()
            if op not in counts:
                raise RuntimeError(f"unexpected instruction {op!r}")
            counts[op] += 1
    return counts


# ---------------------------------------------------------------- 工作负载
class Workload:
    """一个性能推算点：block 前向（prefill）或 KV cache 自回归 1 步（decode）。"""

    def __init__(self, name, kind, real_rows, kv_len=0):
        if kind not in ("prefill", "decode"):
            raise ValueError(f"bad kind: {kind!r}")
        if kind == "prefill" and not 1 <= real_rows <= TILE:
            raise ValueError("prefill real_rows must be 1..8")
        if kind == "decode" and real_rows != 1:
            raise ValueError("decode takes exactly 1 query token")
        if kv_len < 0:
            raise ValueError("kv_len must be >= 0")
        self.name = name
        self.kind = kind
        self.real_rows = real_rows
        self.kv_len = kv_len

    @property
    def tokens(self):
        return self.real_rows if self.kind == "prefill" else 1

    def useful_macs(self):
        """有效 MAC（真实形状）：qkv 3·s·d² + qkᵀ/attn·v 2·s²·d + out/mlp 3·s·d²。

        prefill（s 行）：384·s + 16·s²；decode（1 行、KV 长 t）：384 + 16·t。
        """
        if self.kind == "prefill":
            s = self.real_rows
            return 3 * s * D_MODEL * D_MODEL + 2 * s * s * D_MODEL \
                + 3 * s * D_MODEL * D_MODEL
        return 3 * D_MODEL * D_MODEL + 2 * self.kv_len * D_MODEL \
            + 3 * D_MODEL * D_MODEL

    @property
    def tile_macs(self):
        """tile 口径 MAC：每条 TMMACC 固定 512 MAC（8x8x8，padding 也算）。"""
        return TILE_MACS * MATMULS_PER_BLOCK


# ---------------------------------------------------------------- 周期模型
class CycleModel:
    """方案口径：逐指令执行拍数 + 发射拍 + 标量回退折算。"""

    def __init__(self, name, exec_cycles, scalar=scalar_fallback_cycles,
                 note=""):
        self.name = name
        self.exec_cycles = dict(exec_cycles)
        self.scalar = scalar
        self.note = note

    def mtx_cycles(self, counts):
        return sum(c * (ISSUE_CYCLES + self.exec_cycles[op])
                   for op, c in counts.items() if not op.startswith("BUILTIN"))

    def total_cycles(self, counts, workload):
        builtin = sum(c * (ISSUE_CYCLES + self.exec_cycles[op])
                      for op, c in counts.items() if op.startswith("BUILTIN"))
        return self.mtx_cycles(counts) + builtin \
            + self.scalar(workload.real_rows)


def v01_model():
    exec_cycles = dict(EXEC_CYCLES_V01)
    exec_cycles["BUILTIN:RMSNORM"] = 8 * ((3 * TILE + 1) + SPECIAL_CYCLES)
    exec_cycles["BUILTIN:SOFTMAX"] = 8 * (4 * TILE + (TILE + 1) * SPECIAL_CYCLES)
    return CycleModel("MTX v0.1 顺序核", exec_cycles,
                      note="RTL FSM 契约 + 标量回退")


def v02_model():
    """v0.3 实测契约：8x8 输出驻留脉动 MAC 阵列 —— RTL 实测节拍
    （tb_mtx_array 逐拍断言）。执行拍（不含发射 1 拍）：TMMACC=10
    (8W+2,W=1) TZERO=3 TCONV=4 TADD=4；TLOAD/TSTORE 不变。"""
    exec_cycles = dict(EXEC_CYCLES_V01)
    exec_cycles["TMMACC"] = 10            # 脉动阵列实测
    exec_cycles["TZERO"] = 3
    exec_cycles["TCONV"] = 4
    exec_cycles["TADD"] = 4
    exec_cycles["BUILTIN:RMSNORM"] = 8 * ((3 * TILE + 1) + SPECIAL_CYCLES)
    exec_cycles["BUILTIN:SOFTMAX"] = 8 * (4 * TILE + (TILE + 1) * SPECIAL_CYCLES)
    return CycleModel("MTX v0.3 脉动阵列", exec_cycles,
                      note="RTL 实测契约：tb_mtx_array + cross_check 逐 bit")


def v03_model():
    """v0.3 阵列 + v0.2 硬件算子（CR-2026-001）：BUILTIN 伪指令换硬件指令。
    元素级引擎 tb_mtx_elem 实测（1500 黄金向量逐 bit，accept→done 含发射 1 拍）：
    TEWMUL 69 / TSCAL 69 / TRMSNORM <=270 / TSOFTMAX <=389 / TSILU <=1029（特例短路 453；
    含同步 RF 读等待拍 E_LATCH，2026-12-07 时序修正 +1）；执行拍 = 实测 - 1（发射拍由模型统一加）。
    TEWMUL/TSCAL 供编译器后续替换标量回退（silu/缩放）——本模型保守起见未计该收益。"""
    exec_cycles = dict(EXEC_CYCLES_V01)
    exec_cycles.update(EXEC_CYCLES_MEM512)   # 512bit tile 级访存（CR-2026-002）
    exec_cycles["TMMACC"] = 10
    exec_cycles["TZERO"] = 3
    exec_cycles["TCONV"] = 4
    exec_cycles["TADD"] = 4
    exec_cycles["BUILTIN:RMSNORM"] = 269   # TRMSNORM 硬件（实测界 270-1）
    exec_cycles["BUILTIN:SOFTMAX"] = 388   # TSOFTMAX 硬件（实测界 389-1）
    return CycleModel("MTX v0.3 阵列 + v0.2 硬件算子", exec_cycles,
                      note="tb_mtx_elem 1500 向量逐 bit 实测 + cross_check 对齐")


def v04_model():
    """v0.3 全硬件口径：512bit 访存 + 元素级硬件算子 + 宿主回退全替换。
    silu/缩放/掩码标量回退 -> TSILU(1028)/TSCAL(68)/TADD(4)（各拍数 tb 实测，
    TSILU 取上界 1029-1）；指令流 = 编译器 65 条 + 3 条降级指令（编译器降级
    实施见 sw/moonarc_compiler hw_elem）。"""
    exec_cycles = dict(EXEC_CYCLES_V01)
    exec_cycles.update(EXEC_CYCLES_MEM512)
    exec_cycles["TMMACC"] = 10
    exec_cycles["TZERO"] = 3
    exec_cycles["TCONV"] = 4
    exec_cycles["TADD"] = 4
    exec_cycles["BUILTIN:RMSNORM"] = 269
    exec_cycles["BUILTIN:SOFTMAX"] = 388
    exec_cycles["TSILU"] = 1028        # 实测上界 1029-1
    exec_cycles["TSCAL"] = 68          # 实测 69-1
    return CycleModel("MTX v0.3 全硬件（访存+算子全硬件化）", exec_cycles,
                      scalar=lambda rows: 0,
                      note="回退行全替换：TSILU 1028 + TSCAL 68 + TADD 4（实测）")


# ---------------------------------------------------------------- CPU 参考
class HostModel:
    """CPU 单核纯计算受限参考（偏乐观锚点，无访存/调度开销）。"""

    def __init__(self, clock_ghz=3.0, flops_per_cycle=16, fp8_overhead=1.25):
        self.clock_ghz = float(clock_ghz)
        self.flops_per_cycle = int(flops_per_cycle)
        self.fp8_overhead = float(fp8_overhead)

    def cycles(self, workload, fp8=False):
        flops = 2 * workload.useful_macs()
        c = flops / self.flops_per_cycle
        return c * (self.fp8_overhead if fp8 else 1.0)


# ---------------------------------------------------------------- 估算
def estimate(model, counts, workload, clock_mhz):
    """返回该方案在该工作负载下的估算指标 dict。"""
    mtx = model.mtx_cycles(counts)
    total = model.total_cycles(counts, workload)
    tpu_cycles = total - model.scalar(workload.real_rows)   # 硬件指令 + 内建
    latency_s = total / (clock_mhz * 1e6)
    return {
        "cycles_total": total,
        "cycles_mtx_hw": mtx,
        "cycles_fallback": total - tpu_cycles,
        "latency_s": latency_s,
        "tokens_per_s": workload.tokens / latency_s,
        "gops": 2.0 * workload.useful_macs() / latency_s / 1e9,
        "mac_util": workload.useful_macs() / workload.tile_macs,
    }


def fmt_time(seconds):
    if seconds < 1e-6:
        return "%.3g ns" % (seconds * 1e9)
    if seconds < 1e-3:
        return "%.3g µs" % (seconds * 1e6)
    return "%.3g ms" % (seconds * 1e3)


def md_table(headers, rows):
    lines = ["| " + " | ".join(str(h) for h in headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- 自检
def self_check(counts):
    """推算前的内部一致性校验；不一致直接抛 RuntimeError。"""
    total = sum(counts.values())
    if total != 65:
        raise RuntimeError(f"指令合计 {total} != 65（6 子图契约）")
    if counts["TMMACC"] != MATMULS_PER_BLOCK:
        raise RuntimeError(
            f"TMMACC {counts['TMMACC']} != MATMULS_PER_BLOCK {MATMULS_PER_BLOCK}")
    # 闭式校验：matmul×6 + add×4 + rmsnorm×3 + softmax×3 条
    closed = 8 * 6 + 2 * 4 + 2 * 3 + 1 * 3
    if total != closed:
        raise RuntimeError(f"指令合计 {total} != 闭式 {closed}")
    # 周期模型可加性
    w = Workload("prefill-s8", "prefill", 8)
    m = v01_model()
    recomputed = sum(c * (ISSUE_CYCLES + m.exec_cycles[op])
                     for op, c in counts.items()) + scalar_fallback_cycles(8)
    if recomputed != m.total_cycles(counts, w):
        raise RuntimeError("周期合计与逐条重算不一致")
    # tile MAC 口径
    if w.tile_macs != TILE_MACS * MATMULS_PER_BLOCK:
        raise RuntimeError("tile MAC 口径错误")
    # prefill s=8 恰好铺满 tile（8 个 512-MAC TMMACC 对应 4096 有效 MAC）
    if w.useful_macs() != w.tile_macs:
        raise RuntimeError(
            f"prefill s=8 有效 MAC {w.useful_macs()} != tile MAC {w.tile_macs}")
    return True


# ---------------------------------------------------------------- 报告
def build_report(counts):
    v01 = v01_model()
    v02 = v02_model()
    v03 = v03_model()
    v04 = v04_model()
    host = HostModel()
    clocks = [("FPGA 6.25MHz", 6.25), ("ASIC 目标 100MHz", 100.0)]
    # v0.4：宿主回退替换为 3 条硬件指令（TSILU/TSCAL/TADD-mask）
    counts04 = dict(counts)
    counts04["TADD"] = counts.get("TADD", 0) + 1
    counts04["TSILU"] = 1
    counts04["TSCAL"] = 1

    workloads = [
        Workload("prefill s=1", "prefill", 1),
        Workload("prefill s=4", "prefill", 4),
        Workload("prefill s=8", "prefill", 8),
        Workload("decode t=1", "decode", 1, kv_len=1),
        Workload("decode t=8", "decode", 1, kv_len=8),
    ]
    w8 = workloads[2]
    wdec = workloads[4]

    out = []
    out.append("# Moonarc TPU 性能推算报告（%s）" % SCHEMA)
    out.append("")
    out.append("生成脚本：`sw/bench/perf_report.py`｜口径：指令计数（moonarc_compiler "
               "真实发射）+ 周期模型（rtl/core_top.v FSM 契约 + mac_seq 512 拍契约），"
               "无 RTL/仿真依赖，确定性输出。")
    out.append("")

    out.append("## 1. 指令计数（每 block，6 子图 A–F，与 mtx_backend 逐条一致）")
    out.append("")
    rows = []
    for wl_name in ("prefill（任意 s=1..8）", "decode 步（任意 t）"):
        rows.append([wl_name] + [counts[op] for op in INSTR_ORDER]
                    + [sum(counts.values())])
    out.append(md_table(["工作负载"] + INSTR_ORDER + ["合计"], rows))
    out.append("")
    out.append("注：BUILTIN 为软件伪指令（ISA v0.1 冻结，硬件留 v0.2），计入标量回退。"
               "tile 粒度下指令流与 s/t 无关（padding 行/列照常占节拍）。")
    out.append("")

    out.append("## 2. 周期模型（执行拍数出处 + prefill s=8 分解）")
    out.append("")
    src = {
        "TMMACC": "mac_seq.v busy=512 拍契约（tb_mac_seq 断言）",
        "TZERO": "core_top.v S_ZERO 1 拍",
        "TCONV": "core_top.v S_CONV 发射 64+排空 1",
        "TADD": "core_top.v S_ADD 发射 64+排空 2",
        "TLOAD": "core_top.v S_LOAD 16×32bit 节拍（mem_ready=1）",
        "TSTORE": "core_top.v S_STORE 16 beat×2 相位",
        "BUILTIN:RMSNORM": "标量模型 8 行×(3n+1+1 rsqrt)",
        "BUILTIN:SOFTMAX": "标量模型 8 行×(4n+(n+1) 特殊 op)",
    }
    total8 = v01.total_cycles(counts, w8)
    rows = []
    for op in INSTR_ORDER:
        c = counts[op]
        per = ISSUE_CYCLES + v01.exec_cycles[op]
        rows.append([op, v01.exec_cycles[op], c, c * per,
                     "%.1f%%" % (100.0 * c * per / total8)])
    fb8 = scalar_fallback_cycles(8)
    rows.append(["宿主回退（silu/缩放/掩码）", "%d/行 (+%d/tile)" %
                 (scalar_row_cycles(), SPECIAL_CYCLES),
                 "8 行", fb8, "%.1f%%" % (100.0 * fb8 / total8)])
    out.append(md_table(
        ["指令/回退", "执行拍数", "条数", "prefill s=8 拍数", "占全路径"], rows))
    out.append("")
    sw8 = fb8 + sum(
        counts[op] * (ISSUE_CYCLES + v01.exec_cycles[op])
        for op in INSTR_ORDER if op.startswith("BUILTIN"))
    out.append("每条指令再加发射拍 %d（S_IDLE 握手）。软件侧（BUILTIN 内建 + "
               "宿主回退）合计 %d 拍 = 全路径 %.1f%%；宿主回退 = 8 行 × %d 拍/行 "
               "+ 每 tile 一次 rsqrt %d 拍。"
               % (ISSUE_CYCLES, sw8, 100.0 * sw8 / total8,
                  scalar_row_cycles(), SPECIAL_CYCLES))
    out.append("")

    out.append("## 3. 性能对比表（全路径：MTX 指令 + 内建/宿主回退）")
    out.append("")
    rows = []
    for wl in workloads:
        cpu32 = host.cycles(wl)
        cpu8 = host.cycles(wl, fp8=True)
        ref_lat = cpu32 / (host.clock_ghz * 1e9)
        rows.append([wl.name, "CPU FP32 参考（16 FLOP/拍 @3GHz）", "3 GHz",
                     "%.0f" % cpu32, fmt_time(ref_lat),
                     "%.3g" % (wl.tokens / ref_lat),
                     "%.3g" % (2.0 * wl.useful_macs() / ref_lat / 1e9), "1×"])
        lat8 = cpu8 / (host.clock_ghz * 1e9)
        rows.append([wl.name, "CPU FP8 fake-quant（×1.25 开销）", "3 GHz",
                     "%.0f" % cpu8, fmt_time(lat8),
                     "%.3g" % (wl.tokens / lat8),
                     "%.3g" % (2.0 * wl.useful_macs() / lat8 / 1e9),
                     "%.3g×" % (ref_lat / lat8)])
        for model in (v01, v02, v03, v04):
            for cname, mhz in clocks:
                if model is not v01 and mhz < 100:
                    continue      # v0.3/v0.2 实测只按 ASIC 口径
                e = estimate(model, counts04 if model is v04 else counts, wl, mhz)
                rows.append([wl.name, "%s @%s" % (model.name, cname),
                             "%g MHz" % mhz,
                             "%d" % e["cycles_total"],
                             fmt_time(e["latency_s"]),
                             "%.3g" % e["tokens_per_s"],
                             "%.3g" % e["gops"],
                             "%.3g×" % (ref_lat / e["latency_s"])])
    out.append(md_table(
        ["工作负载", "方案", "时钟", "周期", "延迟", "tokens/s",
         "有效算力 GOPS", "vs CPU-FP32"], rows))
    out.append("")
    out.append("注：CPU 行为纯计算受限锚点（无访存/调度开销，偏乐观）；"
               "MTX v0.1 行为 v0.1 FSM 契约口径；v0.3/v0.2 行为 RTL 实测口径"
               "（tb_mtx_array/tb_mtx_elem 逐拍 + cross_check 全内存逐 bit）。")
    out.append("")

    out.append("## 4. tile 利用率与瓶颈（v0.1 @100MHz 口径）")
    out.append("")
    rows = []
    for wl in workloads:
        e = estimate(v01, counts, wl, 100.0)
        sw = e["cycles_fallback"] + sum(
            counts[op] * (ISSUE_CYCLES + v01.exec_cycles[op])
            for op in INSTR_ORDER if op.startswith("BUILTIN"))
        rows.append([wl.name, wl.useful_macs(), wl.tile_macs,
                     "%.1f%%" % (100.0 * e["mac_util"]),
                     e["cycles_mtx_hw"], sw,
                     "%.1f%%" % (100.0 * sw / e["cycles_total"]),
                     fmt_time(e["latency_s"])])
    out.append(md_table(
        ["工作负载", "有效 MAC", "tile MAC", "MAC 利用率", "MTX 硬件拍",
         "软件（内建+回退）拍", "软件占比", "延迟"], rows))
    out.append("")

    out.append("## 5. 结论")
    out.append("")
    tmmacc_pct = 100.0 * counts["TMMACC"] * (ISSUE_CYCLES + 512) / total8
    out.append("1. 每 block 65 条指令固定（tile 粒度），其中 TMMACC 8 条 × 513 拍 = "
               "%d 拍，占 MTX 硬件拍 %.0f%%、全路径 %.0f%% —— "
               "顺序 MAC 引擎是 v0.1 的绝对大头。"
               % (counts["TMMACC"] * (ISSUE_CYCLES + 512),
                  100.0 * counts["TMMACC"] * (ISSUE_CYCLES + 512)
                  / v01.mtx_cycles(counts), tmmacc_pct))
    out.append("2. decode 步 MAC 利用率仅 %.1f%%（有效 %d vs tile %d MAC）："
               "单 query 只用 tile 一行，KV 长度 1→8 利用率仅 9.8%%→12.5%%，"
               "tile 尾部浪费随序列增长缓解很慢。"
               % (100.0 * wdec.useful_macs() / wdec.tile_macs,
                  wdec.useful_macs(), wdec.tile_macs))
    out.append("3. 软件侧（BUILTIN 内建 + 宿主回退）在 prefill s=8 占全路径 "
               "%.0f%% 拍：v0.1 无硬件的 softmax/rmsnorm/silu 是与 MAC 同量级的"
               "瓶颈，v0.2 内建硬件化收益与脉动阵列同阶。"
               % (100.0 * (total8 - v01.mtx_cycles(counts)) / total8))
    out.append("4. ASIC 100MHz 口径下 prefill s=8 全路径 %.0f 拍 = %s，"
               "decode 步 %s（%.0f tok/s）；FPGA 6.25MHz 演示口径慢 16 倍。"
               % (total8, fmt_time(estimate(v01, counts, w8, 100.0)["latency_s"]),
                  fmt_time(estimate(v01, counts, wdec, 100.0)["latency_s"]),
                  estimate(v01, counts, wdec, 100.0)["tokens_per_s"]))
    out.append("5. v0.3+v0.2 实测口径下访存拍（TLOAD/TSTORE 23+13 条）与宿主回退"
               "（silu 等标量行）升为首要瓶颈——TMMACC 已 46× 提速、TSOFTMAX 3.6×、"
               "TRMSNORM 1.2×；进一步翻倍的抓手是 tile 级访存通路加宽与 silu 硬件化"
               "（TEWMUL/TSCAL 已就位可承接缩放/乘法段）。")
    out.append("6. 相对 v0.1 全路径加速（ASIC 100MHz 同频对比）：prefill s=8 "
               "10053→%d 拍（%.2f×）、decode t=1 7981→%d 拍（%.2f×）；"
               "逐指令：TMMACC 512→11（46.5×）、TCONV 65→5、TADD 66→5、"
               "SOFTMAX 1408→387（3.6×）、RMSNORM 328→269。"
               % (v03.total_cycles(counts, w8),
                  10053.0 / v03.total_cycles(counts, w8),
                  v03.total_cycles(counts, wdec),
                  7981.0 / v03.total_cycles(counts, wdec)))
    out.append("7. v0.3 全硬件口径（512bit 访存 + TSILU/TSCAL/TADD 替换宿主回退）："
               "prefill s=8 %d 拍 = %s（%.2f× vs v0.1，%.2f× vs v0.3 阵列档）；"
               "decode t=1 %d 拍 = %s（%.2f× vs v0.1）。"
               % (v04.total_cycles(counts04, w8),
                  fmt_time(estimate(v04, counts04, w8, 100.0)["latency_s"]),
                  10053.0 / v04.total_cycles(counts04, w8),
                  v03.total_cycles(counts, w8) * 1.0 / v04.total_cycles(counts04, w8),
                  v04.total_cycles(counts04, wdec),
                  fmt_time(estimate(v04, counts04, wdec, 100.0)["latency_s"]),
                  7981.0 / v04.total_cycles(counts04, wdec)))
    out.append("")
    return "\n".join(out)


def main(argv=None):
    counts = count_instructions()
    self_check(counts)
    report = build_report(counts)
    print(report)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "perf_report.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print("\n[written] %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
