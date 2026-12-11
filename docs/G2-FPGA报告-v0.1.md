# G2 FPGA 原型报告：Moonarc MTX 核 @ ECP5-85F（v0.1）

日期：2026-12-06 | 状态：完成 | 归属：Moonarc（TPU）G1/G2 | 目标板：ULX3S ECP5-85F（LFE5U-85F）

---

## 1. 成果

| 交付物 | 状态 |
|---|---|
| `rtl/fpga/build/moonarc_demo.bit`（1,927,725 字节） | ✅ 位流产出（ULX3S-85F / CABGA381 / idcode 0x41111043） |
| 真实布线时序（nextpnr 布局布线级） | ✅ 见 §3——**终结 G1 的时序口径之争** |
| 自校验演示程序（6 条 MTX 指令全链 + 内存比对） | ✅ tb_fpga_demo 仿真 PASS |
| 引脚约束 + 上板手册 | ✅ rtl/fpga/ulx3s.lpf + docs/FPGA上板手册.md |

## 2. 资源占用（ECP5-85F）

| 资源 | 用量 | 可用 | 占比 |
|---|---|---|---|
| TRELLIS_COMB（LUT4 类） | 28,419 | 83,640 | **34.0%** |
| TRELLIS_FF | 12,579 | 83,640 | 15.0% |
| MULT18X18D（DSP） | 1 | 156 | — |
| DP16KD（EBR 块 RAM） | 0 | 208 | 0%（RF 映射为分布式 RAM/逻辑） |

设计**舒适装入**最大档开源生态器件（此前未验证的假设，现已实测确认）。

## 3. 真实布线时序（本报告核心）

| 时钟域 | 实测 Fmax | 约束 | 结论 |
|---|---|---|---|
| clk_core（核核心域，/4 分频） | **9.58 MHz** | 6.25 MHz | ✅ 达标，裕量 53% |
| clk（板载 25MHz 输入，仅分频器） | 662.7 MHz | 25 MHz | ✅ 无忧 |

最差路径：**104.3ns / 417 跳**（逻辑 38.8ns + 布线 65.1ns——布线占 62%）。
起点 = fp32_add 输入寄存器，终点 = mac_seq 写回寄存器（wdata_w）——即「RF/乘积寄存器 → FP32 加减归一舍入 → 累加写回」一个计算级。

**与 G1 ASIC 口径的对照（终结争议）**：
- ASIC（Nangate45）同结构 fp32_add = 7.2ns → ≥125MHz 量级；FPGA LUT4 逻辑 = 38.8ns ≈ **5.4 倍慢**——符合 FPGA 逻辑织体 vs 45nm 标准单元的常识比值；
- G1 的「flat 179ns 是摆率伪影」判定被独立证实：真实布线延时里**布线占 62%**，深逻辑链在 ASIC 口径下并非瓶颈；
- 10.14MHz（未分频版实测 Fmax）→ 分频至 6.25MHz 运行是**工程收敛手段**，不是性能上限；提高 FPGA Fmax 需给 fp32_add 内部插级（改周期契约，另立 CR）。

## 4. 时钟方案

板载 25MHz 固定时钟 → /4 分频 = 6.25MHz 核心域（低于实测 Fmax 9.58MHz ✓）。
双域时钟约束：`FREQUENCY PORT "clk" 25 MHZ` + `FREQUENCY NET "clk_core" 6.25 MHZ`。

## 5. 验证链

tb_fpga_demo 仿真 PASS（6 指令链 + 内存黄金值比对）→ yosys synth_ecp5 → nextpnr-ecp5
布局布线（0 警告，时序达标，退出码 0）→ ecppack 位流。
板上验证待板卡到位（C2 决策未做）；位流烧录流程见上板手册。

## 6. 工具链（可复现）

WSL2 Ubuntu + yosys（win64 Fomu build 862e84eb）+ nextpnr-ecp5 0.7-14-gff96fc5a
（conda 包，chipdb 静态链接；boost1.73/python3.7/icu67 解包于 /opt/moonarc-libs）+ prjtrellis ecppack。
一键脚本：rtl/fpga/build_ecp5.sh（PYTHONHOME/LD_LIBRARY_PATH 已固化）。

## 7. 边界

- 板上实测未做（无板卡）；引脚约束为模板（时钟 G2 各版本一致，LED/按钮需核对官方 LPF）；
- 6.25MHz 是演示运行频率；产品级频率目标在 ASIC 口径（G1 报告）；
- RF 映射为分布式 RAM（0 EBR）：更大模型参数的 RF 可映射 EBR 进一步省逻辑（后续优化项）。
