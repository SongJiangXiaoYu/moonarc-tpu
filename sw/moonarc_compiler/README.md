# moonarc_compiler —— 计算图 → MTX 指令序列（编译器原型）

## v0.2 新增（ISA-Moonarc-v0.2.md §4，CR-2026-001）

- `ewmul`（逐元素乘，2 输入）→ `TEWMUL`：TLOAD×2 / TEWMUL / TSTORE。
- `scale`（标量缩放，1 输入 + 节点属性 `"scalar"`）→ `TSCAL`：
  TZERO C0 / TLOAD 标量 tile / TLOAD 选择器 tile / TMMACC（C0[0][0]=标量）/
  TLOAD / TSCAL / TSTORE。ISA 无 FP32 装载指令，标量按图输入同口径
  E4M3 量化后经 TMMACC 物化进 C 组（`#scl<i>`/`#e00` 为编译器保留 tile 名）。
- `compile_graph(..., hw_norms=True)`：rmsnorm/softmax 降为硬件指令
  `TRMSNORM`/`TSOFTMAX`（§2.1.3 定长超越函数语义）。**注意**：§2.1.2 的定长
  rsqrt 为种子 + 3 次 Newton 迭代，存在大误差点（如 m=1.5×2^odd 时退化到 0），
  不等价于 FP32 精确 rmsnorm；与 `moonarc_engine` 精度口径对齐的路径仍是
  默认 BUILTIN 伪指令（见下）。

## v0.3 新增（ISA-Moonarc-v0.3.md §2.1.4，CR-2026-002 工具链侧，`hw_elem` 开关）

- `silu`（逐元素 SiLU 激活，1 输入）：`hw_elem=True` → `TSILU`
  （TLOAD / TSILU / TSTORE，§2.1.4 定长 expf/recip 链，FP8_RNE 回写）；
  默认 → `BUILTIN SILU` 宿主回退（见下）。
- `mask`（因果掩码，1 输入）：与预置掩码 tile `#msk` 相加（对角及以下 +0、
  严格上三角 -448 = E4M3 饱和值，`moonarc_engine.FP8_MASK` 口径）。
  `hw_elem=True` → `TADD`（TLOAD Ts / TLOAD #msk / TADD / TSTORE）；
  默认 → `BUILTIN MASK` 宿主回退。
- `scale` 的 TSCAL 降级（上文 v0.2）在 `hw_elem` 开关下不变——C 组常数装载
  现有唯一途径即 TZERO + TMMACC 积 1（`#e00` 选择器 tile）；ISA 无 FP32/
  常数装载指令（TCONV 是 C→T 方向），若要免除这 4 条指令开销需 ISA 层增补
  常数装载指令。
- 降级只替换指令流：`memory`/`addresses` 与未降级路径逐字节一致。

**BUILTIN SILU/MASK 是宿主伪指令**（对应 `bench/perf_report.py`
`scalar_row_cycles()` 的 silu/掩码宿主回退行）：语义分别为 FP32 silu
（`moonarc_engine.block.silu`）与同 `#msk` 掩码的 FP32 加法 -> FP8_RNE。
冻结的 sim BUILTIN 名单只有 SOFTMAX/RMSNORM，Simulator 会拒绝执行
SILU/MASK 伪指令——它们本来就在硬件指令流之外。数值对拍与差异位型备案
见 `sw/tests/test_moonarc_compiler_hw_elem.py`（全 256 个 E4M3 输入码穷举：
TSILU 与未降级 FP32/f64 路径 FP8 位型零差异；加式掩码与引擎替换式掩码在
x<=0 输入下位型一致）。

## rmsnorm/softmax 的映射方式（默认路径，v0.1 克隆零变更）

**默认：`BUILTIN` 伪指令**，由 ISA-sim 直接执行软件参考语义；
硬件指令降级见上文 `hw_norms=True`（v0.2 起可用）。

程序形态：

```json
{"op": "BUILTIN", "args": ["SOFTMAX", "T1", "T0"]}
{"op": "BUILTIN", "args": ["RMSNORM", "T1", "T0"]}
```

语义（与 `moonarc_ops` FP32 参考实现一致）：

- `SOFTMAX Td, Ts`：T[s] 的每一行（8 个 E4M3 元素）做 FP32 行 softmax
  （数值稳定：减行最大值），结果 RNE 舍入回 E4M3 写入 T[d]。
- `RMSNORM Td, Ts`：每一行做 `y = x / sqrt(mean(x^2) + eps)`（无仿射权重，
  gain=1），eps = 1e-5，FP32 计算后 RNE 回 E4M3 写入 T[d]。

**为什么默认不用硬件指令（v0.2 起的保留解除）**：v0.1 阶段 ISA 文档 §2 明确
funct3=110/111 "保留给 v0.2"，BUILTIN 不产生 32bit 机器字、不占用 opcode 空间；
v0.2（CR-2026-001）兑现预留编码位后，`hw_norms=True` 可降为 TRMSNORM/TSOFTMAX。
但 BUILTIN 语义（FP32 精确 + eps=1e-5）与 §2.1.3 定长算法（rsqrt 近似）数值
不同，`moonarc_engine`/bench 的 FP32 参考误差界按前者推导，故默认路径保持
BUILTIN 以维持既有精度口径零变更；对 RTL 测试平台而言 BUILTIN 不进硬件指令流。

## 程序形态

每个张量 = 一个 8x8 tile（64B E4M3 行主序）。每个节点物化到内存：

- `matmul`：TLOAD Ta / TLOAD Tb / TZERO C0 / TMMACC C0,Ta,Tb / TCONV T2,C0 / TSTORE
  （乘积精确 FP32、k=0..7 固定顺序累加，输出 TCONV RNE 回 E4M3）
- `add`：TLOAD Ta / TLOAD Tb / TADD Td,Ta,Tb / TSTORE
- `ewmul`：TLOAD Ta / TLOAD Tb / TEWMUL Td,Ta,Tb / TSTORE
- `scale`：TZERO C0 / TLOAD 标量 / TLOAD 选择器 / TMMACC / TLOAD Ts / TSCAL / TSTORE
- `rmsnorm` / `softmax`：TLOAD Ts / BUILTIN / TSTORE（`hw_norms=True` 时为
  TLOAD Ts / TRMSNORM|TSOFTMAX / TSTORE）
- `silu`：TLOAD Ts / BUILTIN SILU / TSTORE（`hw_elem=True` 时为
  TLOAD Ts / TSILU / TSTORE）
- `mask`：TLOAD Ts / BUILTIN MASK / TSTORE（`hw_elem=True` 时为
  TLOAD Ts / TLOAD #msk / TADD / TSTORE）

## 装载格式

ISA 文档 §3 的 JSON：`program` + `memory`（`"0x1000": "hex bytes..."`）+ `entry_pc`。
另加一个工具链扩展键 `xregs`（如 `{"x1": 4096}`）用于初始化基址寄存器——
文档格式未定义初始寄存器状态，没有它 TLOAD/TSTORE 无法执行；loader 忽略其他未知键。
`compile_graph` 返回值额外带 `addresses`（张量名 → 字节地址）方便测试读回输出。

## 限制（v0.1 最小可用）

- 张量形状固定 8x8；每张量 64B、tile 数 ≤ 31（imm12 寻址）。
- 无寄存器分配/指令调度，每个中间结果物化为 E4M3（节点边界即一次量化）。
- 无控制流（v0.1 计算图为直线代码）。
