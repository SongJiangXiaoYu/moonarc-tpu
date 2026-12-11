# Moonarc TPU 性能推算报告（moonarc-perf-v0.1）

生成脚本：`sw/bench/perf_report.py`｜口径：指令计数（moonarc_compiler 真实发射）+ 周期模型（rtl/core_top.v FSM 契约 + mac_seq 512 拍契约），无 RTL/仿真依赖，确定性输出。

## 1. 指令计数（每 block，6 子图 A–F，与 mtx_backend 逐条一致）

| 工作负载 | TLOAD | TSTORE | TZERO | TMMACC | TCONV | TADD | BUILTIN:RMSNORM | BUILTIN:SOFTMAX | 合计 |
|---|---|---|---|---|---|---|---|---|---|
| prefill（任意 s=1..8） | 23 | 13 | 8 | 8 | 8 | 2 | 2 | 1 | 65 |
| decode 步（任意 t） | 23 | 13 | 8 | 8 | 8 | 2 | 2 | 1 | 65 |

注：BUILTIN 为软件伪指令（ISA v0.1 冻结，硬件留 v0.2），计入标量回退。tile 粒度下指令流与 s/t 无关（padding 行/列照常占节拍）。

## 2. 周期模型（执行拍数出处 + prefill s=8 分解）

| 指令/回退 | 执行拍数 | 条数 | prefill s=8 拍数 | 占全路径 |
|---|---|---|---|---|
| TLOAD | 16 | 23 | 391 | 3.9% |
| TSTORE | 32 | 13 | 429 | 4.3% |
| TZERO | 1 | 8 | 16 | 0.2% |
| TMMACC | 512 | 8 | 4104 | 40.8% |
| TCONV | 65 | 8 | 528 | 5.3% |
| TADD | 66 | 2 | 134 | 1.3% |
| BUILTIN:RMSNORM | 328 | 2 | 658 | 6.5% |
| BUILTIN:SOFTMAX | 1408 | 1 | 1409 | 14.0% |
| 宿主回退（silu/缩放/掩码） | 296/行 (+16/tile) | 8 行 | 2384 | 23.7% |

每条指令再加发射拍 1（S_IDLE 握手）。软件侧（BUILTIN 内建 + 宿主回退）合计 4451 拍 = 全路径 44.3%；宿主回退 = 8 行 × 296 拍/行 + 每 tile 一次 rsqrt 16 拍。

## 3. 性能对比表（全路径：MTX 指令 + 内建/宿主回退）

| 工作负载 | 方案 | 时钟 | 周期 | 延迟 | tokens/s | 有效算力 GOPS | vs CPU-FP32 |
|---|---|---|---|---|---|---|---|
| prefill s=1 | CPU FP32 参考（16 FLOP/拍 @3GHz） | 3 GHz | 50 | 16.7 ns | 6e+07 | 48 | 1× |
| prefill s=1 | CPU FP8 fake-quant（×1.25 开销） | 3 GHz | 62 | 20.8 ns | 4.8e+07 | 38.4 | 0.8× |
| prefill s=1 | MTX v0.1 顺序核 @FPGA 6.25MHz | 6.25 MHz | 7981 | 1.28 ms | 783 | 0.000626 | 1.31e-05× |
| prefill s=1 | MTX v0.1 顺序核 @ASIC 目标 100MHz | 100 MHz | 7981 | 79.8 µs | 1.25e+04 | 0.01 | 0.000209× |
| prefill s=1 | MTX v0.3 脉动阵列 @ASIC 目标 100MHz | 100 MHz | 3369 | 33.7 µs | 2.97e+04 | 0.0237 | 0.000495× |
| prefill s=1 | MTX v0.3 阵列 + v0.2 硬件算子 @ASIC 目标 100MHz | 100 MHz | 1496 | 15 µs | 6.68e+04 | 0.0535 | 0.00111× |
| prefill s=1 | MTX v0.3 全硬件（访存+算子全硬件化） @ASIC 目标 100MHz | 100 MHz | 2287 | 22.9 µs | 4.37e+04 | 0.035 | 0.000729× |
| prefill s=4 | CPU FP32 参考（16 FLOP/拍 @3GHz） | 3 GHz | 224 | 74.7 ns | 5.36e+07 | 48 | 1× |
| prefill s=4 | CPU FP8 fake-quant（×1.25 开销） | 3 GHz | 280 | 93.3 ns | 4.29e+07 | 38.4 | 0.8× |
| prefill s=4 | MTX v0.1 顺序核 @FPGA 6.25MHz | 6.25 MHz | 8869 | 1.42 ms | 2.82e+03 | 0.00253 | 5.26e-05× |
| prefill s=4 | MTX v0.1 顺序核 @ASIC 目标 100MHz | 100 MHz | 8869 | 88.7 µs | 4.51e+04 | 0.0404 | 0.000842× |
| prefill s=4 | MTX v0.3 脉动阵列 @ASIC 目标 100MHz | 100 MHz | 4257 | 42.6 µs | 9.4e+04 | 0.0842 | 0.00175× |
| prefill s=4 | MTX v0.3 阵列 + v0.2 硬件算子 @ASIC 目标 100MHz | 100 MHz | 2384 | 23.8 µs | 1.68e+05 | 0.15 | 0.00313× |
| prefill s=4 | MTX v0.3 全硬件（访存+算子全硬件化） @ASIC 目标 100MHz | 100 MHz | 2287 | 22.9 µs | 1.75e+05 | 0.157 | 0.00326× |
| prefill s=8 | CPU FP32 参考（16 FLOP/拍 @3GHz） | 3 GHz | 512 | 171 ns | 4.69e+07 | 48 | 1× |
| prefill s=8 | CPU FP8 fake-quant（×1.25 开销） | 3 GHz | 640 | 213 ns | 3.75e+07 | 38.4 | 0.8× |
| prefill s=8 | MTX v0.1 顺序核 @FPGA 6.25MHz | 6.25 MHz | 10053 | 1.61 ms | 4.97e+03 | 0.00509 | 0.000106× |
| prefill s=8 | MTX v0.1 顺序核 @ASIC 目标 100MHz | 100 MHz | 10053 | 101 µs | 7.96e+04 | 0.0815 | 0.0017× |
| prefill s=8 | MTX v0.3 脉动阵列 @ASIC 目标 100MHz | 100 MHz | 5441 | 54.4 µs | 1.47e+05 | 0.151 | 0.00314× |
| prefill s=8 | MTX v0.3 阵列 + v0.2 硬件算子 @ASIC 目标 100MHz | 100 MHz | 3568 | 35.7 µs | 2.24e+05 | 0.23 | 0.00478× |
| prefill s=8 | MTX v0.3 全硬件（访存+算子全硬件化） @ASIC 目标 100MHz | 100 MHz | 2287 | 22.9 µs | 3.5e+05 | 0.358 | 0.00746× |
| decode t=1 | CPU FP32 参考（16 FLOP/拍 @3GHz） | 3 GHz | 50 | 16.7 ns | 6e+07 | 48 | 1× |
| decode t=1 | CPU FP8 fake-quant（×1.25 开销） | 3 GHz | 62 | 20.8 ns | 4.8e+07 | 38.4 | 0.8× |
| decode t=1 | MTX v0.1 顺序核 @FPGA 6.25MHz | 6.25 MHz | 7981 | 1.28 ms | 783 | 0.000626 | 1.31e-05× |
| decode t=1 | MTX v0.1 顺序核 @ASIC 目标 100MHz | 100 MHz | 7981 | 79.8 µs | 1.25e+04 | 0.01 | 0.000209× |
| decode t=1 | MTX v0.3 脉动阵列 @ASIC 目标 100MHz | 100 MHz | 3369 | 33.7 µs | 2.97e+04 | 0.0237 | 0.000495× |
| decode t=1 | MTX v0.3 阵列 + v0.2 硬件算子 @ASIC 目标 100MHz | 100 MHz | 1496 | 15 µs | 6.68e+04 | 0.0535 | 0.00111× |
| decode t=1 | MTX v0.3 全硬件（访存+算子全硬件化） @ASIC 目标 100MHz | 100 MHz | 2287 | 22.9 µs | 4.37e+04 | 0.035 | 0.000729× |
| decode t=8 | CPU FP32 参考（16 FLOP/拍 @3GHz） | 3 GHz | 64 | 21.3 ns | 4.69e+07 | 48 | 1× |
| decode t=8 | CPU FP8 fake-quant（×1.25 开销） | 3 GHz | 80 | 26.7 ns | 3.75e+07 | 38.4 | 0.8× |
| decode t=8 | MTX v0.1 顺序核 @FPGA 6.25MHz | 6.25 MHz | 7981 | 1.28 ms | 783 | 0.000802 | 1.67e-05× |
| decode t=8 | MTX v0.1 顺序核 @ASIC 目标 100MHz | 100 MHz | 7981 | 79.8 µs | 1.25e+04 | 0.0128 | 0.000267× |
| decode t=8 | MTX v0.3 脉动阵列 @ASIC 目标 100MHz | 100 MHz | 3369 | 33.7 µs | 2.97e+04 | 0.0304 | 0.000633× |
| decode t=8 | MTX v0.3 阵列 + v0.2 硬件算子 @ASIC 目标 100MHz | 100 MHz | 1496 | 15 µs | 6.68e+04 | 0.0684 | 0.00143× |
| decode t=8 | MTX v0.3 全硬件（访存+算子全硬件化） @ASIC 目标 100MHz | 100 MHz | 2287 | 22.9 µs | 4.37e+04 | 0.0448 | 0.000933× |

注：CPU 行为纯计算受限锚点（无访存/调度开销，偏乐观）；MTX v0.1 行为 v0.1 FSM 契约口径；v0.3/v0.2 行为 RTL 实测口径（tb_mtx_array/tb_mtx_elem 逐拍 + cross_check 全内存逐 bit）。

## 4. tile 利用率与瓶颈（v0.1 @100MHz 口径）

| 工作负载 | 有效 MAC | tile MAC | MAC 利用率 | MTX 硬件拍 | 软件（内建+回退）拍 | 软件占比 | 延迟 |
|---|---|---|---|---|---|---|---|
| prefill s=1 | 400 | 4096 | 9.8% | 5602 | 2379 | 29.8% | 79.8 µs |
| prefill s=4 | 1792 | 4096 | 43.8% | 5602 | 3267 | 36.8% | 88.7 µs |
| prefill s=8 | 4096 | 4096 | 100.0% | 5602 | 4451 | 44.3% | 101 µs |
| decode t=1 | 400 | 4096 | 9.8% | 5602 | 2379 | 29.8% | 79.8 µs |
| decode t=8 | 512 | 4096 | 12.5% | 5602 | 2379 | 29.8% | 79.8 µs |

## 5. 结论

1. 每 block 65 条指令固定（tile 粒度），其中 TMMACC 8 条 × 513 拍 = 4104 拍，占 MTX 硬件拍 73%、全路径 41% —— 顺序 MAC 引擎是 v0.1 的绝对大头。
2. decode 步 MAC 利用率仅 12.5%（有效 512 vs tile 4096 MAC）：单 query 只用 tile 一行，KV 长度 1→8 利用率仅 9.8%→12.5%，tile 尾部浪费随序列增长缓解很慢。
3. 软件侧（BUILTIN 内建 + 宿主回退）在 prefill s=8 占全路径 44% 拍：v0.1 无硬件的 softmax/rmsnorm/silu 是与 MAC 同量级的瓶颈，v0.2 内建硬件化收益与脉动阵列同阶。
4. ASIC 100MHz 口径下 prefill s=8 全路径 10053 拍 = 101 µs，decode 步 79.8 µs（12530 tok/s）；FPGA 6.25MHz 演示口径慢 16 倍。
5. v0.3+v0.2 实测口径下访存拍（TLOAD/TSTORE 23+13 条）与宿主回退（silu 等标量行）升为首要瓶颈——TMMACC 已 46× 提速、TSOFTMAX 3.6×、TRMSNORM 1.2×；进一步翻倍的抓手是 tile 级访存通路加宽与 silu 硬件化（TEWMUL/TSCAL 已就位可承接缩放/乘法段）。
6. 相对 v0.1 全路径加速（ASIC 100MHz 同频对比）：prefill s=8 10053→3568 拍（2.82×）、decode t=1 7981→1496 拍（5.33×）；逐指令：TMMACC 512→11（46.5×）、TCONV 65→5、TADD 66→5、SOFTMAX 1408→387（3.6×）、RMSNORM 328→269。
7. v0.3 全硬件口径（512bit 访存 + TSILU/TSCAL/TADD 替换宿主回退）：prefill s=8 2287 拍 = 22.9 µs（4.40× vs v0.1，1.56× vs v0.3 阵列档）；decode t=1 2287 拍 = 22.9 µs（3.49× vs v0.1）。

