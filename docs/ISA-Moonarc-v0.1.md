# Moonarc ISA v0.1（受控基线 · 已冻结）

文档性质：内部技术规范 | 归属：月牙桥边 | 适用产品：Moonarc（TPU，AI 推理加速）
状态：**v0.1 已冻结**（基线日期 2026-12-04，签核人：宋江宇）
冻结纪律：任何变更（含哪怕一位编码）必须走 CR 流程——提出变更 → 影响分析（波及模块、需重跑的验证）→ 宋江宇批准 → 本文档升版本号（v0.1 → v0.2）并全链路（编译器/ISA 模拟器/RTL/测试向量）同步。**不许悄悄改。**
基础：RISC-V RV32I 控制流 + 自定义张量扩展（MTX）

---

## 0. 设计原则

1. **基础指令集**：控制流用 RISC-V RV32I 子集（复用成熟工具链与编译器生态），张量计算走自定义扩展。
2. **自定义扩展命名**：Moonarc Tensor Extension，简称 **MTX**，占用 RISC-V `custom-0` 操作码空间（0x0B）。
3. **数据格式**（与 `sw/moonarc_quant` 逐 bit 一致）：
   - 存储/计算输入：**FP8 E4M3**（1 符号 + 4 指数(bias 7) + 3 尾数；NaN=exp15&mant7；最大 448.0；RNE 舍入；溢出饱和）
   - 累加：**FP32**（IEEE-754 单精度，RNE）
   - BF16 / INT8 为软件栈回退通路，不进 v0.1 硬件 ISA（文档化于软件栈，硬件扩展留给 v0.2）。
4. **极简 v0.1**：只覆盖「矩阵乘 + 数据搬运 + 逐元素加 + 格式转换」硬件闭环；Softmax/RMSNorm 走软件（ISA-sim 内建），硬件加速留给 v0.2。理由：C1 原型阶段正确性 > 覆盖面，每一个硬件指令都必须过仿真签核。

## 1. 程序员模型

| 资源 | 数量 | 说明 |
|---|---|---|
| 标量寄存器 x0–x31 | 32 × 32bit | RV32I 语义（x0 恒 0），控制流/地址计算 |
| 张量寄存器 T0–T7 | 8 × 8×8 FP8 | 数据 tile：8 行 × 8 列 E4M3，行主序，64 B |
| 累加寄存器 C0–C3 | 4 × 8×8 FP32 | 累加 tile：256 B，复位值由 TZERO 设定 |
| PC / 控制流 | — | RV32I 分支跳转（BEQ/BNE/JAL/JALR/LUI/AUIPC）+ ADDI/ADD/SUB 等算术 |

**内存模型（v0.1 扁平）**：单一 32bit 地址空间（字节寻址，小端）。T tile 在内存中为**连续 64 B**（行主序 8×8 FP8），C tile 为连续 256 B（行主序 8×8 FP32）。跨 tile 大跨度布局（stride）是 v0.2 项。

## 2. MTX 指令集（opcode = custom-0 = 0x0B）

指令为标准 32bit RISC-V 编码格式。`funct3` 区分指令，`rd/rs1/rs2` 字段按指令语义复用为 T/C 索引。

| 助记符 | funct3 | 编码字段语义 | 语义 |
|---|---|---|---|
| `TMMACC Cd, Ta, Tb` | 000 | rd=Cd(0–3), rs1=Ta(0–7), rs2=Tb(0–7) | `C[d] += T[a] × T[b]`：8×8×8 矩阵乘累加，FP8×FP8 乘积在 FP32 累加器中求和 |
| `TZERO Cd` | 001 | rd=Cd，rs1=rs2=0 | `C[d] = 0`（全部 64 个 FP32 元素清零） |
| `TCONV Td, Cs` | 010 | rd=Td(0–7), rs1=Cs(0–3) | `T[d] = FP8_RNE(C[s])`：累加 tile 逐元素 RNE 舍入到 E4M3（饱和 ±448） |
| `TLOAD Td, imm(rs1)` | 011 | rd=Td, rs1=x 基址, imm12 | `T[d] ← Mem[x[rs1]+imm]`：读 64 B 连续 tile |
| `TSTORE Ts, imm(rs1)` | 100 | rs2=Ts, rs1=x 基址, imm12 | `Mem[x[rs1]+imm] ← T[s]`：写 64 B 连续 tile |
| `TADD Td, Ta, Tb` | 101 | rd=Td, rs1=Ta, rs2=Tb | `T[d] = FP8_RNE(T[a] + T[b])`：逐元素加（内部 FP32 计算再 RNE 回 FP8） |

其余 funct3（110/111）保留给 v0.2（TSCALE、TSOFTMAX 等）。funct7 固定 0，非 0 视为非法指令（触发 trap）。

### 2.1 语义细则（RTL 与 ISA-sim 的共同裁决基准）

- **TMMACC 乘法**：每对元素 `p = FP8(a) × FP8(b)`，乘积**精确到 FP32**（4bit 尾数 × 4bit 尾数 = 8bit 尾数，无需舍入），按 k=0..7 求和。
- **TMMACC 累加顺序**：按 k 从 0 到 7 **固定顺序**逐个 FP32 加（RNE）。固定顺序是 RTL/模拟器 bit-exact 对齐的前提。
- **TCONV/TADD 舍入**：RNE（round-to-nearest-even）到 E4M3，溢出饱和 ±448.0，NaN 传播到 0x7F。
- **异常**：非法 funct3/funct7 → trap（sim 抛异常；RTL 拉 error 信号）；地址不对齐（tile 基址必须 4B 对齐）→ trap。
- **bit-exact 判定**：RTL 仿真结果与 ISA-sim 结果**逐 bit 相等**为通过（同一程序、同一输入）。

## 3. 程序装载格式（工具链内部）

JSON：`{"program": [{"op": "TLOAD", "args": ["T0", "x1", 0]}, ...], "memory": {"0x1000": "hex bytes..."}, "entry_pc": 0}`
ISA-sim（`sw/moonarc_isa`）与 RTL 测试平台共用此格式生成测试向量。

## 4. 软件栈映射

| 软件层 | 映射 |
|---|---|
| 算子库 `moonarc_ops` | FP32 参考实现 + FP8/BF16/INT8 fake-quant 路径（精度对照基准） |
| 编译器 `moonarc_compiler` | 图（matmul/add/rmsnorm/softmax）→ MTX 指令序列；rmsnorm/softmax 在 sim 中为内建语义 |
| ISA 模拟器 `moonarc_isa` | 逐指令执行本规范；输出内存状态用于对照 |
| RTL | v0.1 实现 TMMACC/TZERO/TCONV/TLOAD/TSTORE/TADD 全部 6 条 + 解码器 + 顺序 MAC 引擎 |

## 5. RTL 微架构约定（C1 v0.1）

- **顺序 MAC 引擎**：每周期 1 次 FP8 乘 + FP32 加，TMMACC 耗 512 周期。脉动阵列为 v0.2 优化项（正确性签核后换实现，语义不变）。
- 模块划分：`fp8_e4m3_mul`（乘法精确到 FP32）→ `fp32_add`（RNE）→ `mac_seq`（顺序引擎）→ `tensor_rf`（T/C 寄存器堆）→ `mtx_decoder`（funct3 译码）→ `core_top`（FSM + 简单内存接口 req/addr/wdata/rdata）。
- 测试平台用 Icarus Verilog（12.0）；黄金向量由 `rtl/tools/gen_vectors.py` 生成（复用 `sw/moonarc_quant` 的 FP8 编解码）。

## 6. 版本规则

v0.1 冻结后：新增指令必须用保留 funct3；已定义指令的语义/编码**不可变更**（只能弃用）；变更走 CR 流程并触发受影响模块增量验证。

## 7. 变更记录

| 版本 | 日期 | 变更 | 签核 |
|---|---|---|---|
| v0.1 | 2026-12-04 | 初版冻结：MTX 6 条指令（TMMACC/TZERO/TCONV/TLOAD/TSTORE/TADD），程序员模型与测试向量格式 | 宋江宇（G0 签核） |
