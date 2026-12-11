# 量化实验报告：Qwen2.5-1.5B 现代架构 FP8 校准（G1）

日期：2026-12-05 | 状态：完成 | 归属：Moonarc（TPU）G1 数值校准

---

## 1. 目的

把 GPT-2 124M 的量化实验结论迁移到 **1–3B 级现代架构**（RMSNorm / GQA / RoPE / SwiGLU）验证，
重点复验 GPT-2 上的规则「tied embedding/lm_head 禁用 per-channel 缩放」是否普适。

## 2. 方法

- 模型：Qwen2.5-1.5B-Instruct（28 层 / 1536 隐藏 / 12 头 GQA(2 KV) / 词表 151936 / tied embedding / BF16）
- 实现：numpy 独立前向（RoPE 半切分约定 / RMSNorm / SiLU），冒烟验证健全：
  「The capital of France is」→ top-1 = " Paris" ✓
- 快核 `_fp8_rt_np` 与黄金模型（moonarc_quant）2 万样本逐 bit 一致后启用
- 口径与 GPT-2 实验同：校准段 1024 token（与评估段不重叠）+ 评估 8 段 × 256 token；
  embedding 查表不量化；W8A8（权重 per-channel/直转按变体，激活 per-tensor）
- 指标：logits 余弦 / KL 每位置 / top-1 一致率（相对 fp32 基线）

## 3. 结果

| 变体 | 说明 | cos | KL/位置 | top-1 |
|---|---|---|---|---|
| direct | 全部直接 E4M3 转换 | 0.9945 | 0.0387 | 0.863 |
| **mix** | 隐藏层 per-channel + 激活缩放 + tied embedding 直转 | 0.9955 | 0.0264 | 0.876 |
| **allpch** | 上者基础上 tied embedding 也 per-channel | 0.9957 | **0.0244** | **0.884** |

（校准 1024 token 与评估 2048 token 不重叠；语料 tiny-shakespeare；总运行 24.7 分钟）

## 4. 发现（与 GPT-2 对照）

| | GPT-2 124M | Qwen2.5-1.5B |
|---|---|---|
| direct | KL 0.036（最优） | KL 0.0387 |
| tied embedding per-channel | **KL 0.814（灾难，排序扰乱）** | **KL 0.0244（最优）** |

**结论：GPT-2 上「tied embedding 禁 per-channel」的规则不是普适规律，是 GPT-2 124M 特定现象**（其
排序扰乱机制在诊断实验中真实存在，但该机制在 Qwen2.5-1.5B 上不发作）。量化方案必须按模型族
逐个验证、以端到端指标（KL/top-1）定夺，不许把单模型结论当通用规则。

**稳健默认 = mix**：两个模型上均安全且接近最优。allpch 是模型相关的上行空间，
对该模型族验证后才可用。

## 5. 边界与后续

- 覆盖 1–3B 级 ✓（产品目标「兼顾 1–3B 高吞吐」的实测口径）；
- 7B–13B 主目标仍待实验（Qwen2.5-7B 权重 ~15GB，需层流式加载 + 复用本实验管线）；
- 规则修订已同步：skill chip-dev、product-deliverable-docs/references/product-decisions.md；
- 结果数据：experiments/results/qwen15b_fp8.json；实验脚本：experiments/qwen_fp8_calibration.py
  （含权重量化缓存——首版每遍前向重复量化全部权重，慢 40 倍，已修）。
