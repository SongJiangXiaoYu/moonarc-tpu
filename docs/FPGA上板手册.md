# Moonarc MTX FPGA 上板手册（ULX3S ECP5-85F）

文档性质：内部技术手册 | 归属：月牙桥边 | 适用产品：Moonarc（TPU）C2 FPGA 原型

---

## 1. 成品清单（rtl/fpga/）

| 文件 | 说明 |
|---|---|
| fpga_top.v | 演示顶层：6 条 MTX 指令全链（TLOAD×2 → TZERO → TMMACC → TCONV → TSTORE）+ 结果自校验 |
| demo_mem.hex | 演示数据：tile A（行 i 全 FP8(i+1)）+ tile B（单位阵），期望结果 = A 精确值 |
| tb_fpga_demo.v | 仿真测试台（已 PASS：指令链 + 内存比对全对） |
| ulx3s.lpf | 引脚约束（⚠ 烧录前对照你板卡版本官方 LPF 核对 LED/按钮引脚） |
| build_ecp5.sh | 一键构建（WSL2 内运行）：yosys → nextpnr 布局布线 → 位流 |
| gen_demo_mem.py | 重新生成演示数据 |

## 2. 构建（需 WSL2，重启生效后）

```bash
# 在 WSL2 Ubuntu 内，仓库根目录：
bash rtl/fpga/build_ecp5.sh
```

产出：
- `rtl/fpga/build/moonarc_demo.bit` —— ULX3S-85F 位流
- `rtl/fpga/build/timing_report.json` —— **真实布线时序**（含布线电容的 Fmax，终结时序口径之争）

## 3. 烧录

```bash
# fujprog（ULX3S 官方工具）或 openFPGALoader：
fujprog rtl/fpga/build/moonarc_demo.bit
# 或
openFPGALoader -b ulx3s rtl/fpga/build/moonarc_demo.bit
```

## 4. 板上行为

1. 上电/按复位键 → 核执行 6 条指令（TMMACC 512 MAC 周期主导，25MHz 下 <1ms）；
2. 自校验：把 TSTORE 写回内存的 16 个字与手算黄金值逐字比对；
3. **绿 LED 慢闪 = 通过**（全部指令 + 内存比对正确）；**红 LED 常亮 = 失败**（任一指令异常或比对不符）。

## 5. 验证依据（构建前已过）

- `tb_fpga_demo` 仿真 PASS（指令链 + 比对逻辑端到端）；
- 底层核 81/81 软件测试、7/7 测试台、20/20 逐 bit 交叉验证（见 docs/G1-综合报告-v0.2.md）。

## 6. 已知边界

- 引脚约束为模板：ULX3S 不同版本（v2.0/v3.0.x）引脚存在差异，时钟 G2 各版一致，LED/按钮请核对官方 LPF；
- 位流生成依赖 WSL2（工具链：nextpnr-ecp5 + prjtrellis，chipdb 已静态链接于 nextpnr）；
- **运行频率**：核心域 = 板载 25MHz / 4 = 6.25MHz（布线实测 Fmax 9.58MHz，裕量 53%，见 docs/G2-FPGA报告-v0.1.md）。
