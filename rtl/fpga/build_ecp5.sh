#!/bin/bash
# ============================================================================
# Moonarc C2 FPGA 构建脚本（ECP5 目标：yosys synth_ecp5 -> nextpnr -> 位流）
#   依赖（WSL2 Ubuntu，装好后本脚本直接可跑）：
#     /d/oss-cad/fpga/tools/nextpnr-ecp5/bin/nextpnr-ecp5  （chipdb 已静态链接）
#     /d/oss-cad/fpga/tools/prjtrellis/bin/ecppack
#   用法（在 WSL 内，仓库根目录）：bash rtl/fpga/build_ecp5.sh
# ============================================================================
set -e
cd "$(dirname "$0")/../.."   # 仓库根

# 依赖库（conda boost1.73/python3.7/icu67 解包在 WSL ext4，符号链接有效）
export LD_LIBRARY_PATH=/opt/moonarc-libs/lib
# nextpnr 内嵌 Python 解释器的 stdlib
export PYTHONHOME=/opt/moonarc-libs

# Windows 侧 yosys（WSL 可直接调用 .exe）
YOSYS="/mnt/d/oss-cad/yosys-native/bin/yosys.exe"
NEXTPNR="/mnt/d/oss-cad/fpga/tools/nextpnr-ecp5/bin/nextpnr-ecp5"
ECPPACK="/mnt/d/oss-cad/fpga/tools/prjtrellis/bin/ecppack"

OUT=rtl/fpga/build
mkdir -p "$OUT"

echo "== 1/3 综合（yosys synth_ecp5）=="
"$YOSYS" -p "
  read_verilog rtl/core_top.v rtl/tensor_rf.v rtl/mac_seq.v rtl/fp8_e4m3_mul.v rtl/fp32_add.v rtl/fp32_to_fp8.v rtl/mtx_decoder.v rtl/fpga/fpga_top.v
  synth_ecp5 -top fpga_top -json $OUT/fpga_top.json
"

echo "== 2/3 布局布线（nextpnr-ecp5，25MHz 目标）=="
"$NEXTPNR" --85k --package CABGA381 \
  --json "$OUT/fpga_top.json" \
  --lpf rtl/fpga/ulx3s.lpf \
  --textcfg "$OUT/fpga_top.config" \
  --freq 25 --report "$OUT/timing_report.json"

echo "== 3/3 位流（ecppack）=="
"$ECPPACK" --idcode 0x41111043 "$OUT/fpga_top.config" "$OUT/moonarc_demo.bit"

echo "完成：$OUT/moonarc_demo.bit（ULX3S-85F 位流）"
