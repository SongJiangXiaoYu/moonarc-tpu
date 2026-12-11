# Moonarc TPU 开发仓（monorepo）

Moonarc 第一代推理芯片开发代码仓。路线：中路线（FPGA 验证 + 成熟制程/Chiplet 流片）。
开发模式：AI 辅助实现 + 人工决策门（G0–G5）审查——ISA、量化数值格式与交付判据均由本人定稿。协作节奏：每日/每两日同步。

## 决策记录（已定稿）
| 项 | 结论 |
|---|---|
| ISA | RISC-V 基础指令集 + 自定义张量扩展 |
| 目标模型 | 7B–13B 量化模型为主，兼顾 1–3B 高吞吐 |
| 数值格式 | FP8 (E4M3) 为主 + BF16 回退 + INT8 敏感层兜底 |
| 交付形态 | PCIe 加速卡（内存接口倾向 GDDR6） |

## 目录
- `docs/` — ISA 草案、微架构说明书、验证计划、数值格式规范
- `sw/` — 软件栈：量化工具链 `moonarc_quant`（先行）、编译器/算子库（后续）
- `rtl/` — C1 阶段 RTL（SystemVerilog，待启动）

## 当前阶段
C0 软件栈先行 → **进行中**（量化工具链地基已完成，14/14 测试通过）

## 验证
```
cd sw && python -m unittest discover -s tests -v
```
测试基准：ml_dtypes.float8_e4m3fn（OCP/JAX 参考实现）逐码位对照 + RNE 舍入口径 + 误差界。

---

## 关于本仓库

本仓库是**个人独立开发**项目的公开发布版本（作者：张越，GitHub：@SongJiangXiaoYu）。

发布版本相对本地开发仓做了收敛，便于他人复现与审阅：剔除模型权重、原始数据集、依赖与构建产物、
本机绝对路径与任何凭据私钥；不保留历史提交，仅提供当前可验证快照。

- 产品主页：https://a8chcdl4jka39.space.mcode.cn
- 许可证：MIT（见 [LICENSE](LICENSE)）
