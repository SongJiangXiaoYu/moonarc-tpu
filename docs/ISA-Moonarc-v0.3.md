# Moonarc ISA v0.3（受控基线）

文档性质：内部技术规范 | 归属：月牙桥边 | 适用产品：Moonarc（TPU，AI 推理加速）
状态：**v0.3 生效**（2026-12-07，CR-2026-002 批准人：宋江宇）
变更纪律（继承 v0.1）：任何变更（含哪怕一位编码）必须走 CR 流程——提出变更 → 影响分析 → 宋江宇批准 → 升版本号并全链路同步。**不许悄悄改。**
基础：RISC-V RV32I 控制流 + 自定义张量扩展（MTX）

---

## 0. 设计原则（继承 v0.1，第 4 条修订）

1. **基础指令集**：控制流用 RISC-V RV32I 子集，张量计算走自定义扩展。
2. **自定义扩展命名**：Moonarc Tensor Extension（MTX），占用 RISC-V `custom-0` 操作码空间（0x0B）。
3. **数据格式**（与 `sw/moonarc_quant` 逐 bit 一致）：
   - 存储/计算输入：**FP8 E4M3**（1 符号 + 4 指数(bias 7) + 3 尾数；NaN=exp15&mant7；最大 448.0；RNE 舍入；溢出饱和）
   - 累加：**FP32**（IEEE-754 单精度，RNE）
   - BF16 / INT8 为软件栈回退通路，不进硬件 ISA。
4. **v0.2 元素级扩展**（CR-2026-001）：兑现 v0.1 预留的 funct3=110/111 编码位，
   新增 TRMSNORM/TSOFTMAX/TEWMUL/TSCAL，消除 transformer 算子的软件回退瓶颈。
   v0.1 六条指令语义**零变更**。

## 1. 程序员模型（继承 v0.1 不变）

| 资源 | 数量 | 说明 |
|---|---|---|
| 标量寄存器 x0–x31 | 32 × 32bit | RV32I 语义（x0 恒 0） |
| 张量寄存器 T0–T7 | 8 × 8×8 FP8 | 数据 tile：8 行 × 8 列 E4M3，行主序，64 B |
| 累加寄存器 C0–C3 | 4 × 8×8 FP32 | 累加 tile：256 B，复位值由 TZERO 设定 |
| PC / 控制流 | — | RV32I 分支跳转 + 算术 |

**内存模型（v0.1 扁平，v0.2 不变）**：32bit 字节地址空间（小端）。T tile 连续 64 B，C tile 连续 256 B。

## 2. MTX 指令集（opcode = custom-0 = 0x0B）

| 助记符 | funct3 | 编码字段语义 | 语义 |
|---|---|---|---|
| `TMMACC Cd, Ta, Tb` | 000 | rd=Cd(0–3), rs1=Ta(0–7), rs2=Tb(0–7) | `C[d] += T[a] × T[b]`（8×8×8） |
| `TZERO Cd` | 001 | rd=Cd，rs1=rs2=0 | `C[d] = 0` |
| `TCONV Td, Cs` | 010 | rd=Td, rs1=Cs | `T[d] = FP8_RNE(C[s])` |
| `TLOAD Td, imm(rs1)` | 011 | rd=Td, rs1=x 基址, imm12 | `T[d] ← Mem[...]`（64 B） |
| `TSTORE Ts, imm(rs1)` | 100 | rs2=Ts, rs1=x 基址, imm12 | `Mem[...] ← T[s]`（64 B） |
| `TADD Td, Ta, Tb` | 101 | rd=Td, rs1=Ta, rs2=Tb | `T[d] = FP8_RNE(T[a] + T[b])` |
| **`TEWMUL Td, Ta, Tb`** | **110** | rd=Td, rs1=Ta, rs2=Tb | `T[d] = FP8_RNE(T[a] × T[b])`：逐元素乘（E4M3×E4M3 精确积 + RNE 回 E4M3） |
| **`TRMSNORM Td, Ts`** | **110** | rd=Td, rs1=Ts, rs2=0, funct7=0 | `T[d] = FP8_RNE(T[s] × rsqrt(mean_j(T[s][i][j]²)))`：逐行（i=0..7）均方根归一；FP32 内部计算 |
| **`TSOFTMAX Td, Ts`** | **110** | rd=Td, rs1=Ts, rs2=1, funct7=0 | `T[d] = FP8_RNE(softmax_row(T[s]))`：逐行 softmax；FP32 内部计算 |
| **`TSCAL Td, Ts, Cs`** | **111** | rd=Td, rs1=Ts, rs2=Cs(0–3), funct7=0 | `T[d] = FP8_RNE(T[s] × C[s][0][0])`：以 C 组元素 [0][0] 为标量缩放 |
| **`TSILU Td, Ts`** | **111** | rd=Td, rs1=Ts, rs2=0, funct7=1 | `T[d] = silu(T[s])`：逐元素 SiLU（Swish）激活 x·σ(x)；FP32 内部计算（v0.3 新增） |

funct3=110 内以 rs2 区分（0=T[a]/T[b] 双操作数为 TEWMUL；rs2=0 且只用 rs1 为 TRMSNORM？**不**——
TEWMUL 用 rs2=Ta(0–7) 非零语义歧义修订：**funct7 区分**：funct7=0000000+rs2=Tb 为 TEWMUL；
funct7=0000001 为 TRMSNORM（rs2 忽略）；funct7=0000010 为 TSOFTMAX（rs2 忽略）。
funct3=111：funct7=0 为 TSCAL；funct7=1 为 TSILU（v0.3，CR-2026-002）。
funct7 其他值仍为非法（trap）。

## 2.1 语义细则（RTL 与 ISA-sim 的共同裁决基准）

### 2.1.1 v0.1 继承条款（不变）

- **TMMACC 乘法**：`p = FP8(a) × FP8(b)` 乘积**精确到 FP32**，按 k=0..7 **固定顺序**逐个 FP32 RNE 加。
- **TCONV/TADD 舍入**：RNE 到 E4M3，溢出饱和 ±448.0，NaN 传播到 0x7F。
- **异常**：非法 funct3/funct7 → trap；地址非 4B 对齐 → trap。
- **bit-exact 判定**：RTL 与 ISA-sim 同程序同输入**逐 bit 相等**。

### 2.1.2 v0.2 新增：内部 FP32 超越函数的定长算法（bit-exact 根基）

所有常数为 FP32 hex 位型；每个算术步骤单次 RNE。**任何实现（sim/RTL/FPGA）必须严格按此计算，结果逐 bit 相等。**

**缩放 `expscale(y, n)`**（y FP32，n 整数 ∈[-150,127]）：计算 `FP32_RNE(y × 2^n)`；
2^n 的乘法按「指数域加 n 后规格化 + RNE」实现（含下溢到次规格化的 RNE）；上溢饱和 +max(0x7F7FFFFF)、
下溢饱和 0；NaN 输入输出 0x7FC00000。

**`recip(x)`**（x 有限非零）：x = 1.f × 2^E（次规格化先规格化记 E）。
种子按尾数高 2 位 i 取表：`c = [0x3F800000, 0x3F4CCCCD, 0x3F266666, 0x3F147AE1]`（≈1.0, 0.8, 0.65, 0.58），
`y0 = expscale(c[i], -E)`。迭代 3 次：`y := FP32_RNE(y × FP32_RNE(2.0 − FP32_RNE(x × y)))`，
其中 2.0 = 0x40000000。输出 y3。特例：x=0 → ±INF(0x7F800000 按符号)；x=±INF → ±0；NaN → 0x7FC00000。

**`rsqrt(x)`**（x 有限 > 0）：x = 1.f × 2^E，`q = floor(E/2)`，`y0 = expscale(0x3F800000, -q)`。
迭代 3 次：`y := FP32_RNE(y × FP32_RNE(1.5 − FP32_RNE(0.5 × FP32_RNE(x × y × y))))`，
其中 1.5 = 0x3FC00000、0.5 = 0x3F000000。输出 y3。特例：x=0 → +INF；x<0 → 0x7FC00000；NaN → 0x7FC00000。

**`expf(x)`**（x 有限）：常数 ln2c = 0x3F317218、invln2 = 0x3FB8AA3B。
1. `n = RNE_int(FP32_RNE(x × invln2))`（就近取整，ties-to-even）；
2. `r = FP32_RNE(x − FP32_RNE(FP32_RNE(n) × ln2c))`（RNE_int 的 n 先转回 FP32）；
3. `P` 按固定 Horner 递推（**顺序即语义**，每步 RNE）：
   `u = c5; u = RNE(u×r + c4); u = RNE(u×r + c3); u = RNE(u×r + c2); u = RNE(u×r + c1); P = RNE(u×r + 1)`
   ——即 P(r) = 1 + r + r²/2 + r³/6 + r⁴/24 + r⁵/120 的 Horner 形式，
   系数（FP32 hex）：c1=0x3F800000(1), c2=0x3F000000(1/2), c3=0x3E2AAAAB(1/6),
   c4=0x3D2AAAAB(1/24), c5=0x3C088889(1/120)；乘 r 与加系数均为 FP32 RNE；
4. `y = expscale(P, n)`。特例：x = −INF → 0；x = +INF → +INF；NaN → 0x7FC00000；
   上溢按 expscale 饱和。**n 钳位约定**：RNE_int 的结果钳位到 [−2048, 2048]（超出 expscale
   正常域 [−150,127] 的 n 由 expscale 的饱和/清零规则收尾，钳位不影响最终结果）。

### 2.1.3 v0.2 新增指令语义

- **TEWMUL**：逐元素 `T[d][i][j] = FP8_RNE(T[a][i][j] × T[b][i][j])`，乘法同 TMMACC 乘法（精确积），
  舍入同 TCONV/TADD（RNE、饱和、NaN→0x7F）。
- **TRMSNORM**：逐行 i：`m = FP32_RNE(Σ_j T[s][i][j]² / 8)`（平方为精确积，按 j=0..7 固定顺序 RNE 加，
  最后 FP32_RNE(× 0x3E000000=1/8)）；`g = rsqrt(m)`；`T[d][i][j] = FP8_RNE(FP32_RNE(T[s][i][j] × g))`。
  特例：m=0 → g 按 rsqrt(0)=+INF，`0×INF` → 0x7F（NaN）→ 输出 0x7F 行。
  （勘误 2026-12-07：原 v0.2 初稿误写常数 0x3E800000（实为 1/4）；正文公式 /8 为准，常数更正为
  0x3E000000（=2^-3=1/8），CR-2026-001 实施勘误登记。）
- **TSOFTMAX**：逐行 i：`M = max_j T[s][i][j]`（NaN 视为最大，输出行为全 0x7F）；
  `e_j = expf(FP32_RNE(T[s][i][j] − M))`；`S = FP32_RNE(Σ_j e_j / 1)`（j=0..7 固定顺序 RNE 加）；
  `q = recip(S)`；`T[d][i][j] = FP8_RNE(FP32_RNE(e_j × q))`。
- **TSCAL**：`T[d][i][j] = FP8_RNE(FP32_RNE(T[s][i][j] × C[cs][0][0]))`——C 组由 rs2 指定（0–3），
  取元素 C[cs][0][0] 作标量。
  （v0.3 澄清勘误：v0.2 该条「乘为精确积 + RNE 回 E4M3」与「FP8_RNE(FP32_RNE(×))」并存有歧义；
  实现与黄金向量按 FP32_RNE 先行（双舍入）落地并双向对拍锁定（sw 测试 pin 位型
  xs=0x39/c=0x3F71C71D→0x38），v0.3 起以 FP8_RNE(FP32_RNE(×)) 为唯一语义。）
- **TSILU**（v0.3，CR-2026-002）：逐元素 `x = dec(T[s][i][j])`；
  `e = expf(FP32_RNE(−x))`（复用 §2.1.2 定长 expf，零改动）；`s = FP32_RNE(e + 1)`；
  `q = recip(s)`（复用 §2.1.2 定长 recip）；`y = FP32_RNE(x × q)`；
  `T[d][i][j] = FP8_RNE(y)`（舍入同 TCONV/TADD：RNE、饱和 ±448、NaN→0x7F）。
  特例（机械链导出）：x=NaN → 0x7F；x=+INF → e=0 → q=0.5 → y=+INF → 饱和 0x7E；
  x=−INF → e=+INF → q=0 → y=−INF×0 → NaN → 0x7F；x=±0 → y=±0 → 0x00/0x80。

## 3. 程序装载格式（不变）

JSON：`{"program": [...], "memory": {...}, "entry_pc": 0}`。

## 4. 软件栈映射

| 软件层 | 映射 |
|---|---|
| 算子库 `moonarc_ops` | FP32 参考 + fake-quant 路径 |
| 编译器 `moonarc_compiler` | 图 → MTX 指令；v0.2 起 rmsnorm/softmax/逐元素乘/缩放 降为硬件指令 |
| ISA 模拟器 `moonarc_isa` | 逐指令执行本规范（v0.2 含定长超越函数） |
| RTL | v0.2 实现全部 10 条 + 元素级单元（exp/recip/rsqrt 定长流水） |

## 5. RTL 微架构约定（v0.3 实现，语义不变）

- **输出驻留脉动 MAC 阵列**（8×8，ROWS 参数化）：TMMACC 10 拍（执行拍）、TADD/TCONV 4 拍、TZERO 3 拍；
  节拍为实现口径，只许收紧不许放宽（断言逐拍精确）。
- 元素级单元：单份定长流水 exp/recip/rsqrt 引擎 + 行归约树；各指令节拍以 tb 精确断言为准
  （实测口径 TEWMUL/TSCAL 69 拍、TRMSNORM ≤270、TSOFTMAX ≤389、TSILU ≤1029（NaN/特例短路 453），
  含同步 RF 读等待拍——CR-2026-002 实施勘误：原草案「TEWMUL 8 拍」等为占位数，以实测为准）。
- 访存通路 512bit（tile 级 1-2 拍；ISA 64B tile 语义不变——微架构备案 CR-2026-002）。
- 测试平台 Icarus Verilog 12.0；黄金向量复用 `sw/moonarc_quant` 编解码。

## 6. 版本规则

已定义指令的语义/编码不可变更（只能弃用）；新增用保留编码位；变更走 CR。

## 7. 变更记录

| 版本 | 日期 | 变更 | 签核 |
|---|---|---|---|
| v0.1 | 2026-12-04 | 初版冻结：MTX 6 条指令，程序员模型与测试向量格式 | 宋江宇（G0 签核） |
| v0.2 | 2026-12-07 | CR-2026-001：新增 TEWMUL/TRMSNORM/TSOFTMAX/TSCAL（funct3=110/111 + funct7 区分）；定义 expf/recip/rsqrt/expscale 定长 bit 级算法；v0.1 六条语义零变更 | 宋江宇（CR-2026-001 批准） |
| v0.3 | 2026-12-07 | CR-2026-002：新增 TSILU（funct3=111/funct7=1，逐元素 SiLU，复用定长 expf/recip）；TSCAL 舍入澄清为 FP8_RNE(FP32_RNE(×))（v0.2 歧义勘误，实现/黄金双向锁定）；微架构备案：访存通路 512bit（64B tile 语义不变） | 宋江宇（CR-2026-002 批准） |
