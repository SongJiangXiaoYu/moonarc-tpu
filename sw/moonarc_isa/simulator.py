# -*- coding: utf-8 -*-
"""MTX 逐指令执行器（ISA 文档 §2.1 语义细则的权威实现）。

v0.1 六条（语义零变更）：
- TMMACC：FP8 x FP8 乘积精确到 FP32（E4M3 有效数 4bit x 4bit = 8bit，FP32
  24bit 有效数精确表示），k=0..7 固定顺序逐个 FP32 RNE 加到累加器。
- TZERO：C[d] 全部 64 个 FP32 元素清零。
- TCONV / TADD：RNE 舍入到 E4M3，溢出饱和 ±448，NaN -> 0x7F
  （统一走 moonarc_quant.encode_e4m3 / decode_e4m3，与量化包逐 bit 一致）。
- TLOAD / TSTORE：连续 64B tile（行主序 8x8 E4M3），有效地址 = x[rs1] + imm12，
  基址必须 4B 对齐，否则 AlignmentError（trap）。
- 非法 funct3/funct7、TZERO rs1/rs2 非 0、T/C 索引越界 -> IllegalInstructionError。
- rmsnorm/softmax 为软件内建语义（BUILTIN 伪指令，见 README.md），
  FP32 计算后 RNE 回 E4M3；rmsnorm 无权重，eps = 1e-5。

v0.2 新增（ISA-Moonarc-v0.2.md §2.1.2/§2.1.3，CR-2026-001）：
- TEWMUL / TRMSNORM / TSOFTMAX / TSCAL 元素级指令，内部 FP32 定长超越函数
  （f32math.py：expscale/recip/rsqrt/expf，与 RTL 黄金向量逐 bit 一致）。

v0.3 新增（ISA-Moonarc-v0.3.md §2.1.4，CR-2026-002）：
- TSILU 逐元素 SiLU：复用定长 expf/recip 的 FP32 双精度链（f32math.silu_f32），
  FP8_RNE 回写；TSCAL 舍入澄清为 FP8_RNE(FP32_RNE(×))（双舍入，与既有实现一致）。
"""
import numpy as np

from moonarc_quant import decode_e4m3, encode_e4m3

from .encoding import (
    FUNCT3,
    decode_word,
    encode_instruction,
    parse_c_index,
    parse_t_index,
    parse_x_index,
)
from .errors import (
    AlignmentError,
    IllegalInstructionError,
    MoonarcISAError,
    ProgramFormatError,
)
from .f32math import expf, recip, rsqrt, silu_f32
from .memory import Memory, TILE_BYTES

TILE_ROWS = 8
TILE_COLS = 8
RMSNORM_EPS = 1e-5
ADDR_SPACE = 1 << 32


def _codes_to_f32(codes):
    """8x8 E4M3 码字 -> 8x8 FP32 数组。"""
    return np.array(
        [[decode_e4m3(int(codes[i, j])) for j in range(TILE_COLS)]
         for i in range(TILE_ROWS)],
        dtype=np.float32)


def _f32_to_codes(arr):
    """8x8 FP32 -> 8x8 E4M3 码字（RNE、饱和 ±448、NaN->0x7F）。"""
    return np.array(
        [[encode_e4m3(float(arr[i, j])) for j in range(TILE_COLS)]
         for i in range(TILE_ROWS)],
        dtype=np.uint8)


class Simulator:
    """MTX ISA 模拟器：扁平 32bit 地址空间、x0-x31、T0-T7、C0-C3、顺序执行。"""

    def __init__(self):
        self.memory = Memory()
        self.x = [0] * 32
        self.T = np.zeros((8, TILE_ROWS, TILE_COLS), dtype=np.uint8)   # E4M3 码字
        self.C = np.zeros((4, TILE_ROWS, TILE_COLS), dtype=np.float32)  # FP32
        self.program = []
        self.pc = 0

    # ------------------------------------------------------------ loading

    def load(self, image):
        """装载 ISA 文档 §3 的 JSON 格式：program / memory / entry_pc。

        可选扩展键：xregs（{"x1": 4096, ...} 初始标量寄存器），
        用于 TLOAD/TSTORE 的基址寄存器初始化（文档格式未含，工具链必需）。
        未知额外键忽略。
        """
        if not isinstance(image, dict):
            raise ProgramFormatError("program image must be a dict")
        for key in ("program", "memory", "entry_pc"):
            if key not in image:
                raise ProgramFormatError(f"program image missing {key!r}")
        program = image["program"]
        if not isinstance(program, list):
            raise ProgramFormatError("'program' must be a list")
        self.program = program
        entry = int(image["entry_pc"])
        if not 0 <= entry <= len(self.program):
            raise ProgramFormatError(f"entry_pc {entry} out of range")
        self.pc = entry

        mem = image["memory"]
        if not isinstance(mem, dict):
            raise ProgramFormatError("'memory' must be a dict")
        for key, hexstr in mem.items():
            addr = int(key, 0) if isinstance(key, str) else int(key)
            self.memory.write_hex(addr, hexstr)

        self.x = [0] * 32
        xregs = image.get("xregs") or {}
        if not isinstance(xregs, dict):
            raise ProgramFormatError("'xregs' must be a dict")
        for key, val in xregs.items():
            idx = parse_x_index(key) if isinstance(key, str) else int(key)
            if idx != 0:
                self.x[idx] = int(val) & 0xFFFFFFFF  # x0 恒 0
        return self

    # ------------------------------------------------------------ execution

    def run(self):
        """从当前 pc 顺序执行到程序末尾；返回 self。"""
        while self.pc < len(self.program):
            self.step()
        return self

    def step(self):
        item = self.program[self.pc]
        self.pc += 1
        if not isinstance(item, dict) or "op" not in item:
            raise ProgramFormatError(f"bad program item: {item!r}")
        op = item["op"]
        args = item.get("args", [])
        if not isinstance(args, (list, tuple)):
            raise ProgramFormatError(f"bad args: {args!r}")
        if isinstance(op, str) and op.upper() == "BUILTIN":
            self._exec_builtin(list(args))
        else:
            word = encode_instruction(op, args)  # 编码往返保证解码合法性
            self.execute_word(word)

    def execute_word(self, word):
        """执行一个 32bit 机器字（解码含全部非法编码检查）。"""
        op, args = decode_word(word)
        if op == "TMMACC":
            self._exec_tmmacc(parse_c_index(args[0]), parse_t_index(args[1]),
                              parse_t_index(args[2]))
        elif op == "TZERO":
            self._exec_tzero(parse_c_index(args[0]))
        elif op == "TCONV":
            self._exec_tconv(parse_t_index(args[0]), parse_c_index(args[1]))
        elif op == "TLOAD":
            self._exec_tload(parse_t_index(args[0]), parse_x_index(args[1]), args[2])
        elif op == "TSTORE":
            self._exec_tstore(parse_t_index(args[0]), parse_x_index(args[1]), args[2])
        elif op == "TADD":
            self._exec_tadd(parse_t_index(args[0]), parse_t_index(args[1]),
                            parse_t_index(args[2]))
        elif op == "TEWMUL":
            self._exec_tewmul(parse_t_index(args[0]), parse_t_index(args[1]),
                              parse_t_index(args[2]))
        elif op == "TRMSNORM":
            self._exec_trmsnorm(parse_t_index(args[0]), parse_t_index(args[1]))
        elif op == "TSOFTMAX":
            self._exec_tsoftmax(parse_t_index(args[0]), parse_t_index(args[1]))
        elif op == "TSCAL":
            self._exec_tscal(parse_t_index(args[0]), parse_t_index(args[1]),
                             parse_c_index(args[2]))
        elif op == "TSILU":
            self._exec_tsilu(parse_t_index(args[0]), parse_t_index(args[1]))
        else:  # pragma: no cover - decode_word 不可能给出其他助记符
            raise IllegalInstructionError(f"unhandled op {op}")

    # ------------------------------------------------------------ semantics

    def _exec_tmmacc(self, d, a, b):
        """C[d] += T[a] x T[b]：乘积精确 FP32，k=0..7 固定顺序 FP32 RNE 累加。"""
        ta = _codes_to_f32(self.T[a])
        tb = _codes_to_f32(self.T[b])
        acc = self.C[d]
        for k in range(TILE_COLS):
            prod = ta[:, [k]] * tb[[k], :]   # FP8xFP8 乘积精确到 FP32，无舍入
            acc = np.float32(acc + np.float32(prod))  # FP32 RNE 加
        self.C[d] = acc

    def _exec_tzero(self, d):
        """C[d] = 0（64 个 FP32 元素清零）。"""
        self.C[d] = np.zeros((TILE_ROWS, TILE_COLS), dtype=np.float32)

    def _exec_tconv(self, d, s):
        """T[d] = FP8_RNE(C[s])：RNE 到 E4M3、饱和 ±448、NaN->0x7F。"""
        self.T[d] = _f32_to_codes(self.C[s])

    def _exec_tadd(self, d, a, b):
        """T[d] = FP8_RNE(T[a] + T[b])：内部 FP32 计算再 RNE 回 FP8。"""
        ta = _codes_to_f32(self.T[a])
        tb = _codes_to_f32(self.T[b])
        self.T[d] = _f32_to_codes(np.float32(ta + tb))

    # --------------------------------------- v0.2 元素级指令（§2.1.3 语义细则）

    def _exec_tewmul(self, d, a, b):
        """T[d] = FP8_RNE(T[a] x T[b])：逐元素乘（E4M3xE4M3 精确积 + RNE 回 E4M3）。

        乘法同 TMMACC 乘法（乘积精确到 FP32），舍入同 TCONV/TADD
        （RNE、饱和 ±448、NaN->0x7F）。"""
        ta = _codes_to_f32(self.T[a])
        tb = _codes_to_f32(self.T[b])
        with np.errstate(invalid="ignore"):
            prod = np.float32(ta * tb)   # 8bit 尾数精确积，无舍入
        self.T[d] = _f32_to_codes(prod)

    def _exec_trmsnorm(self, d, s):
        """T[d] = FP8_RNE(T[s] x rsqrt(mean_j(T[s][i][j]^2)))：逐行均方根归一。

        §2.1.3：平方为精确积，按 j=0..7 固定顺序 FP32 RNE 加，
        最后 FP32_RNE(x 0x3E800000=1/8)；g = rsqrt(m)（§2.1.2 定长算法）；
        T[d][i][j] = FP8_RNE(FP32_RNE(T[s][i][j] x g))。
        m=0 -> g=+INF，0xINF -> 0x7F（NaN）-> 输出 0x7F 行。"""
        x = _codes_to_f32(self.T[s])
        out = np.zeros((TILE_ROWS, TILE_COLS), dtype=np.uint8)
        for i in range(TILE_ROWS):
            acc = np.float32(0.0)
            for j in range(TILE_COLS):
                sq = np.float32(x[i, j] * x[i, j])   # 平方为精确积
                acc = np.float32(acc + sq)           # j=0..7 固定顺序 RNE 加
            m = np.float32(acc * np.float32(0.125))  # FP32_RNE(x 1/8)
            g = rsqrt(m)
            with np.errstate(invalid="ignore"):
                y = np.float32(x[i, :] * g)          # FP32_RNE(x x g)
            for j in range(TILE_COLS):
                out[i, j] = encode_e4m3(float(y[j]))
        self.T[d] = out

    def _exec_tsoftmax(self, d, s):
        """T[d] = FP8_RNE(softmax_row(T[s]))：逐行 softmax（FP32 内部计算）。

        §2.1.3：M = max_j T[s][i][j]（NaN 视为最大 -> 输出行全 0x7F）；
        e_j = expf(FP32_RNE(T[s][i][j] - M))；S = j=0..7 固定顺序 RNE 加；
        q = recip(S)；T[d][i][j] = FP8_RNE(FP32_RNE(e_j x q))。"""
        x = _codes_to_f32(self.T[s])
        out = np.zeros((TILE_ROWS, TILE_COLS), dtype=np.uint8)
        for i in range(TILE_ROWS):
            row = x[i]
            m = np.float32(np.max(row))              # NaN 传播 = NaN 视为最大
            e = np.empty(TILE_COLS, dtype=np.float32)
            for j in range(TILE_COLS):
                e[j] = expf(np.float32(row[j] - m))
            acc = np.float32(0.0)
            for j in range(TILE_COLS):
                acc = np.float32(acc + e[j])         # j=0..7 固定顺序 RNE 加
            q = recip(acc)
            with np.errstate(invalid="ignore"):
                y = np.float32(e * q)
            for j in range(TILE_COLS):
                out[i, j] = encode_e4m3(float(y[j]))
        self.T[d] = out

    def _exec_tscal(self, d, s, cs):
        """T[d] = FP8_RNE(FP32_RNE(T[s] x C[cs][0][0]))：以 C 组 [0][0] 标量缩放。

        C 组由 rs2（编码字段）指定（0-3）。乘积 FP32_RNE 后 RNE 回 E4M3
        （舍入同 TEWMUL：RNE、饱和 ±448、NaN->0x7F）。"""
        c = np.float32(self.C[cs][0, 0])
        xs = _codes_to_f32(self.T[s])
        with np.errstate(invalid="ignore"):
            scaled = np.float32(xs * c)              # FP32_RNE(x x c)
        self.T[d] = _f32_to_codes(scaled)

    def _exec_tsilu(self, d, s):
        """T[d] = FP8_RNE(silu(T[s]))：逐元素 SiLU（Swish）激活 x * sigmoid(x)。

        ISA v0.3 §2.1.4（CR-2026-002）：x = dec(T[s][i][j])；
        e = expf(FP32_RNE(-x))（§2.1.2 定长 expf）；s = FP32_RNE(e + 1)；
        q = recip(s)（§2.1.2 定长 recip）；y = FP32_RNE(x x q)；
        T[d][i][j] = FP8_RNE(y)（RNE、饱和 ±448、NaN->0x7F）。
        特例（机械链导出）：x=NaN -> 0x7F；x=+INF -> 0x7E；x=-INF -> 0x7F；
        x=±0 -> 0x00/0x80。逐元素走 f32math.silu_f32，每步单次 FP32 RNE。"""
        x = _codes_to_f32(self.T[s])
        out = np.zeros((TILE_ROWS, TILE_COLS), dtype=np.uint8)
        for i in range(TILE_ROWS):
            for j in range(TILE_COLS):
                y = silu_f32(x[i, j])
                out[i, j] = encode_e4m3(float(y))
        self.T[d] = out

    def _eff_addr(self, x_idx, imm):
        addr = self.x[x_idx] + int(imm)
        if addr < 0 or addr + TILE_BYTES > ADDR_SPACE:
            raise MoonarcISAError(
                f"tile access out of 32-bit space: x{x_idx}={self.x[x_idx]} imm={imm}")
        if addr % 4 != 0:
            raise AlignmentError(
                f"tile base 0x{addr:x} not 4-byte aligned (x{x_idx}={self.x[x_idx]} imm={imm})")
        return addr

    def _exec_tload(self, d, x_idx, imm):
        """T[d] <- Mem[x[rs1]+imm]：读 64B 连续 tile。"""
        addr = self._eff_addr(x_idx, imm)
        self.T[d] = np.frombuffer(self.memory.read(addr, TILE_BYTES),
                                  dtype=np.uint8).reshape(TILE_ROWS, TILE_COLS).copy()

    def _exec_tstore(self, s, x_idx, imm):
        """Mem[x[rs1]+imm] <- T[s]：写 64B 连续 tile。"""
        addr = self._eff_addr(x_idx, imm)
        self.memory.write(addr, self.T[s].tobytes())

    # ------------------------------------------------------------ builtins

    def _exec_builtin(self, args):
        """BUILTIN 伪指令（软件内建语义，见 README.md）。

        args: [名称, Td, Ts]，名称 ∈ {SOFTMAX, RMSNORM}，按 tile 行（8 元素）计算，
        FP32 计算后 RNE 回 E4M3。
        """
        if len(args) != 3:
            raise ProgramFormatError(f"BUILTIN args: [NAME, Td, Ts], got {args!r}")
        name = str(args[0]).upper()
        d = parse_t_index(args[1])
        s = parse_t_index(args[2])
        x = _codes_to_f32(self.T[s])
        if name == "SOFTMAX":
            m = np.max(x, axis=1, keepdims=True)
            e = np.exp(np.float32(x - m))
            y = np.float32(e / np.sum(e, axis=1, keepdims=True))
        elif name == "RMSNORM":
            ms = np.mean(np.float32(x * x), axis=1, keepdims=True)
            r = np.sqrt(np.float32(ms + np.float32(RMSNORM_EPS)))
            y = np.float32(x / r)
        else:
            raise MoonarcISAError(f"unknown BUILTIN {name!r}")
        self.T[d] = _f32_to_codes(y)

    # ------------------------------------------------------------ helpers

    def read_tile(self, t_idx):
        """返回 T[t] 的 8x8 FP32 解码视图（调试/对照用）。"""
        return _codes_to_f32(self.T[t_idx])

    def read_accum(self, c_idx):
        """返回 C[c] 的 8x8 FP32 副本。"""
        return self.C[c_idx].copy()

    def read_mem_tile(self, addr):
        """从内存读一个 64B tile 并解码为 8x8 FP32。"""
        data = np.frombuffer(self.memory.read(addr, TILE_BYTES), dtype=np.uint8)
        return _codes_to_f32(data.reshape(TILE_ROWS, TILE_COLS))
