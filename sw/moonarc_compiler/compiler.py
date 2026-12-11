# -*- coding: utf-8 -*-
"""编译器原型：计算图（matmul/add/rmsnorm/softmax/ewmul/scale/silu/mask）
-> MTX 指令序列。

每个张量 = 一个 8x8 tile（64B，E4M3 行主序）。v0.1 最小可用：
不做寄存器分配/调度优化，每个节点物化到内存（FP8）。

v0.2（ISA-Moonarc-v0.2.md §4，CR-2026-001）：
  * 新图算子 "ewmul"（逐元素乘）-> TEWMUL、"scale"（标量缩放，节点属性
    "scalar"）-> TSCAL；标量经 E4M3 输入量化后由 TZERO+TMMACC 物化到 C0[0][0]
    （ISA 无 FP32 装载指令，C 组内容只能由 TMMACC 产生）。
  * rmsnorm/softmax 两算子默认仍发 BUILTIN 伪指令（v0.1 兼容路径，语义带
    eps=1e-5，与 moonarc_engine 精度口径一致）；hw_norms=True 时降为硬件指令
    TRMSNORM/TSOFTMAX（§2.1.3 定长超越函数语义，注意其定长 rsqrt 为 3 次
    Newton 迭代近似，不等价于 FP32 精确 rmsnorm）。

v0.3（ISA-Moonarc-v0.3.md §2.1.4，CR-2026-002 工具链侧，hw_elem 开关）：
  * 新图算子 "silu"（逐元素 SiLU 激活）与 "mask"（因果掩码，与预置掩码
    tile '#msk' 相加：对角及以下 +0、严格上三角 -448 = E4M3 饱和值，
    moonarc_engine.FP8_MASK 口径）。
  * hw_elem=True 时宿主回退降级为硬件指令：
      silu  -> TSILU（§2.1.4 定长 expf/recip 链，FP8_RNE 回写）
      mask  -> TADD（与预置 mask tile '#msk' 相加，饱和 ±448）
      scale -> TSCAL（既有降级不变：C 组常数由 TZERO C_s + TMMACC 积 1
               物化——常数先入 T 常数 tile（E4M3 输入量化），借 '#e00'
               选择器 tile（仅 [0][0]=1）做 TMMACC，使 C_s[0][0]=标量，
               其余 63 元素为 0。ISA 无 FP32/常数装载指令，TCONV 是 C->T
               方向，故这是不加 ISA 层改动的唯一途径；如需免除该 4 指令
               开销需 ISA 增补常数装载指令）。
  * hw_elem=False（默认）silu/mask 发 BUILTIN 伪指令（SILU/MASK，宿主回退
    语义，对应 bench/perf_report.py scalar_row_cycles() 的 silu/掩码行）；
    BUILTIN SILU/MASK 是工具链级宿主伪指令，不在冻结的 sim BUILTIN 名单
    （SOFTMAX/RMSNORM）内，Simulator 会拒绝执行——与"宿主回退"拍数口径
    一致，语义分别为 FP32 silu（moonarc_engine.block.silu）与掩码相加。
  * 降级只替换指令流，memory/addresses 布局与未降级路径逐字节一致。
"""
import numpy as np

from moonarc_quant import encode_e4m3

TILE_ROWS = 8
TILE_COLS = 8
TILE_BYTES = 64
BASE_ADDR = 0x1000
BASE_REG = "x1"
MAX_TILES = 31  # imm12 上限 2047 -> 最多 31 个 tile

# scale 节点的编译期辅助 tile（保留名前缀 '#'，图输入不可占用）
SCL_E00_TILE = "#e00"   # 仅 [0][0] = 1.0，作 TMMACC 的选择器
SCL_PREFIX = "#scl"     # 标量 tile 前缀，每 scale 节点一个（#scl<i>，仅 [0][0] = 标量）

# mask 节点的预置因果掩码 tile（保留名，hw_elem 降级为 TADD 的加数）
MASK_TILE = "#msk"      # [i][j] = 0（j<=i，可见）/-448（j>i，未来位置）
MASK_FILL = -448.0      # E4M3 可精确表示的饱和值（moonarc_engine.FP8_MASK 口径）


def _is_reserved(name):
    return isinstance(name, str) and name.startswith("#")


class CompileError(Exception):
    """计算图不合法（形状/算子/张量引用错误）。"""


def _tile_array(data, name):
    arr = np.asarray(data, dtype=np.float64)
    if arr.shape != (TILE_ROWS, TILE_COLS):
        raise CompileError(
            f"tensor {name!r} shape {arr.shape} != ({TILE_ROWS}, {TILE_COLS})")
    return arr


def _tile_hex(arr):
    codes = [encode_e4m3(float(v)) for v in arr.ravel()]  # 行主序
    return bytes(codes).hex()


def compile_graph(nodes, inputs, hw_norms=False, hw_elem=False):
    """把小计算图编译为 ISA 文档 §3 的装载 JSON。

    nodes: [{"op": "matmul"|"add"|"rmsnorm"|"softmax"|"ewmul"|"scale"|"silu"|"mask",
             "inputs": [名字, ...], "output": 名字,
             "scalar": 数值（仅 scale）}, ...]（按序执行）
    inputs: {名字: 8x8 float 数组}（图的输入张量，编译时量化到 E4M3 写入 memory）
    hw_norms: False（默认）rmsnorm/softmax 发 BUILTIN 伪指令（v0.1 兼容路径）；
              True 降为硬件指令 TRMSNORM/TSOFTMAX（ISA v0.2 §2.1.3）。
    hw_elem: False（默认）silu/mask 发 BUILTIN 伪指令（SILU/MASK 宿主回退，
              bench/perf_report.py scalar_row_cycles() 口径；注意 sim 的
              BUILTIN 名单冻结为 SOFTMAX/RMSNORM，宿主伪指令不在其列）；
              True 降为硬件指令 silu->TSILU、mask->TADD(+#msk)（ISA v0.3
              §2.1.4 / v0.1 TADD）；scale 无论开关均维持既有 TSCAL 降级。

    返回 dict：
      program   [{"op","args"}, ...]（含 BUILTIN 伪指令，见 README.md）
      memory    {"0x1000": "hex bytes", ...}（输入张量初值）
      entry_pc  0
      xregs     {"x1": BASE_ADDR}（基址寄存器初始化，工具链扩展键）
      addresses {张量名: 字节地址}（方便测试读回输出）
    """
    if not isinstance(nodes, (list, tuple)):
        raise CompileError("nodes must be a list")
    if not isinstance(inputs, dict):
        raise CompileError("inputs must be a dict")

    addresses = {}
    order = []

    def reserve(name):
        if not isinstance(name, str) or not name:
            raise CompileError(f"bad tensor name: {name!r}")
        if name in addresses:
            return
        if len(order) >= MAX_TILES:
            raise CompileError("too many tiles for imm12 addressing")
        addresses[name] = BASE_ADDR + len(order) * TILE_BYTES
        order.append(name)

    tiles = {}
    for name, data in inputs.items():
        if _is_reserved(name):
            raise CompileError(f"tensor name {name!r} is reserved for the compiler")
        tiles[name] = _tile_array(data, name)
        reserve(name)

    arities = {"matmul": 2, "add": 2, "rmsnorm": 1, "softmax": 1,
               "ewmul": 2, "scale": 1, "silu": 1, "mask": 1}
    program = []
    scale_scratch_used = False
    mask_scratch_used = False

    def ensure_scale_scratch():
        """首次 scale 节点：把标量辅助 tile 物化进 memory（E4M3 输入量化口径）。"""
        nonlocal scale_scratch_used
        if scale_scratch_used:
            return
        scale_scratch_used = True
        e00 = np.zeros((TILE_ROWS, TILE_COLS))
        e00[0, 0] = 1.0
        tiles[SCL_E00_TILE] = e00
        reserve(SCL_E00_TILE)

    def ensure_mask_scratch():
        """首次 mask 节点：物化预置因果掩码 tile（两路径同布局，降级只换指令流）。"""
        nonlocal mask_scratch_used
        if mask_scratch_used:
            return
        mask_scratch_used = True
        msk = np.zeros((TILE_ROWS, TILE_COLS))
        for i in range(TILE_ROWS):
            for j in range(TILE_COLS):
                if j > i:                     # 未来位置：加 -448（饱和掩码）
                    msk[i, j] = MASK_FILL
        tiles[MASK_TILE] = msk
        reserve(MASK_TILE)

    for node in nodes:
        if not isinstance(node, dict):
            raise CompileError(f"bad node: {node!r}")
        op = node.get("op")
        if op not in arities:
            raise CompileError(f"unsupported op: {op!r}")
        srcs = node.get("inputs")
        out = node.get("output")
        if not isinstance(srcs, (list, tuple)) or len(srcs) != arities[op]:
            raise CompileError(f"{op} expects {arities[op]} inputs, got {srcs!r}")
        for s in srcs:
            if s not in addresses:
                raise CompileError(f"unknown tensor {s!r} referenced by {op}")
        if out in addresses:
            raise CompileError(f"duplicate output tensor {out!r}")
        if _is_reserved(out):
            raise CompileError(f"output name {out!r} is reserved for the compiler")

        def off(name, _base=BASE_ADDR):
            return addresses[name] - _base

        if op == "matmul":
            a, b = srcs
            reserve(out)
            program += [
                {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                {"op": "TLOAD", "args": ["T1", BASE_REG, off(b)]},
                {"op": "TZERO", "args": ["C0"]},
                {"op": "TMMACC", "args": ["C0", "T0", "T1"]},
                {"op": "TCONV", "args": ["T2", "C0"]},
                {"op": "TSTORE", "args": ["T2", BASE_REG, off(out)]},
            ]
        elif op == "add":
            a, b = srcs
            reserve(out)
            program += [
                {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                {"op": "TLOAD", "args": ["T1", BASE_REG, off(b)]},
                {"op": "TADD", "args": ["T2", "T0", "T1"]},
                {"op": "TSTORE", "args": ["T2", BASE_REG, off(out)]},
            ]
        elif op == "ewmul":
            a, b = srcs
            reserve(out)
            program += [
                {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                {"op": "TLOAD", "args": ["T1", BASE_REG, off(b)]},
                {"op": "TEWMUL", "args": ["T2", "T0", "T1"]},
                {"op": "TSTORE", "args": ["T2", BASE_REG, off(out)]},
            ]
        elif op == "scale":
            (a,) = srcs
            scalar = node.get("scalar")
            if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
                raise CompileError(f"scale expects numeric 'scalar', got {scalar!r}")
            ensure_scale_scratch()
            scl_name = f"{SCL_PREFIX}{len(program)}"   # 每 scale 节点独立标量 tile
            scl = np.zeros((TILE_ROWS, TILE_COLS))
            scl[0, 0] = float(scalar)
            tiles[scl_name] = scl
            reserve(scl_name)
            reserve(out)
            program += [
                {"op": "TZERO", "args": ["C0"]},
                {"op": "TLOAD", "args": ["T2", BASE_REG, off(scl_name)]},
                {"op": "TLOAD", "args": ["T3", BASE_REG, off(SCL_E00_TILE)]},
                {"op": "TMMACC", "args": ["C0", "T2", "T3"]},   # C0[0][0] = 标量
                {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                {"op": "TSCAL", "args": ["T1", "T0", "C0"]},
                {"op": "TSTORE", "args": ["T1", BASE_REG, off(out)]},
            ]
        elif op == "silu":
            (a,) = srcs
            reserve(out)
            if hw_elem:
                program += [
                    {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                    {"op": "TSILU", "args": ["T1", "T0"]},
                    {"op": "TSTORE", "args": ["T1", BASE_REG, off(out)]},
                ]
            else:
                program += [
                    {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                    {"op": "BUILTIN", "args": ["SILU", "T1", "T0"]},
                    {"op": "TSTORE", "args": ["T1", BASE_REG, off(out)]},
                ]
        elif op == "mask":
            (a,) = srcs
            ensure_mask_scratch()
            reserve(out)
            if hw_elem:
                program += [
                    {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                    {"op": "TLOAD", "args": ["T1", BASE_REG, off(MASK_TILE)]},
                    {"op": "TADD", "args": ["T2", "T0", "T1"]},
                    {"op": "TSTORE", "args": ["T2", BASE_REG, off(out)]},
                ]
            else:
                program += [
                    {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                    {"op": "BUILTIN", "args": ["MASK", "T1", "T0"]},
                    {"op": "TSTORE", "args": ["T1", BASE_REG, off(out)]},
                ]
        elif op == "rmsnorm":
            (a,) = srcs
            reserve(out)
            if hw_norms:
                program += [
                    {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                    {"op": "TRMSNORM", "args": ["T1", "T0"]},
                    {"op": "TSTORE", "args": ["T1", BASE_REG, off(out)]},
                ]
            else:
                program += [
                    {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                    {"op": "BUILTIN", "args": ["RMSNORM", "T1", "T0"]},
                    {"op": "TSTORE", "args": ["T1", BASE_REG, off(out)]},
                ]
        else:  # softmax
            (a,) = srcs
            reserve(out)
            if hw_norms:
                program += [
                    {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                    {"op": "TSOFTMAX", "args": ["T1", "T0"]},
                    {"op": "TSTORE", "args": ["T1", BASE_REG, off(out)]},
                ]
            else:
                program += [
                    {"op": "TLOAD", "args": ["T0", BASE_REG, off(a)]},
                    {"op": "BUILTIN", "args": ["SOFTMAX", "T1", "T0"]},
                    {"op": "TSTORE", "args": ["T1", BASE_REG, off(out)]},
                ]

    memory = {f"0x{addresses[name]:x}": _tile_hex(tiles[name]) for name in tiles}
    return {
        "program": program,
        "memory": memory,
        "entry_pc": 0,
        "xregs": {BASE_REG: BASE_ADDR},
        "addresses": addresses,
    }
