# moonarc_isa —— MTX ISA 模拟器

严格按 `docs/ISA-Moonarc-v0.1.md`（v0.1 六条，语义零变更）与
`docs/ISA-Moonarc-v0.2.md`（v0.2 元素级扩展，CR-2026-001）实现，
是 RTL 逐 bit 对照的黄金模型。

## 实现范围

- 10 条 MTX 指令逐指令执行器：TMMACC/TZERO/TCONV/TLOAD/TSTORE/TADD（v0.1）
  + TEWMUL/TRMSNORM/TSOFTMAX/TSCAL（v0.2）。
- 32bit RISC-V 编码（opcode = custom-0 = 0x0B），`encode_instruction` / `decode_word`
  双向可用；执行走"编码→解码→执行"，非法编码天然抛 trap。
- 语义细则逐字遵守：
  - TMMACC：FP8×FP8 乘积精确到 FP32（4bit×4bit 有效数 = 8bit，FP32 无需舍入），
    k=0..7 固定顺序逐个 FP32 RNE 累加；
  - TCONV/TADD：RNE 舍入到 E4M3、溢出饱和 ±448、NaN→0x7F
    （复用 `moonarc_quant` 编解码，逐 bit 一致）；
  - v0.2 编码（§2）：funct3=110 以 funct7 区分（0=TEWMUL、1=TRMSNORM、
    2=TSOFTMAX，rs2 忽略）、funct3=111=TSCAL（funct7=0，rs2=Cs 0-3）；
    其余 funct7 → trap；T/C 索引越界 → trap。
  - 非法 funct7 / TZERO rs1/rs2≠0 / T、C 索引越界 →
    `IllegalInstructionError`；tile 基址非 4B 对齐 → `AlignmentError`。
- v0.2 元素级语义（§2.1.3）与内部 FP32 定长超越函数（§2.1.2，`f32math.py`：
  expscale/recip/rsqrt/expf，含次规格化 1.f 归一化、expf 固定 5 乘 5 加 Horner、
  n 钳位 ±2048），与 rtl/tb/vectors/fp32_{recip,rsqrt,exp}.txt 黄金向量逐 bit 一致。
- 内存模型：扁平 32bit 字节地址空间、小端、未初始化字节读 0；
  T tile 连续 64B（8×8 E4M3 行主序）。

## 装载格式（ISA 文档 §3）

```json
{"program": [{"op": "TLOAD", "args": ["T0", "x1", 0]}, ...],
 "memory": {"0x1000": "hex bytes..."},
 "entry_pc": 0}
```

工具链扩展可选键 `xregs`（`{"x1": 4096}`）初始化标量寄存器（x0 恒 0）；
未知额外键忽略。`entry_pc` 是 program 列表下标，顺序执行到末尾（v0.1 无分支）。

## BUILTIN 伪指令

`{"op": "BUILTIN", "args": ["SOFTMAX"|"RMSNORM", "Td", "Ts"]}` 由 sim 直接执行
软件参考语义（按 tile 行，FP32 计算后 RNE 回 E4M3，rmsnorm eps=1e-5、无权重）。
v0.1 阶段不占用保留 funct3；v0.2 起对应硬件指令 TRMSNORM/TSOFTMAX 已实现
（编译器 `hw_norms=True` 路径），BUILTIN 保留为 v0.1 兼容语义（带 eps）。
