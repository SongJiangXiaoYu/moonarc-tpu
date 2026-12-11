#!/bin/bash
# Moonarc G1 综合脚本：yosys + Nangate45 liberty 映射，输出相对 PPA 数据
#   1) Nangate45 为公开 45nm 库，数字用于方案间相对比较；绝对 PPA 需代工厂 PDK。
#   2) 用显式 pass 流水线替代 synth 整脚本：跳过 SAT-based resource sharing（SHARE），
#      避免 SAT 组合爆炸；所有模块同一方法学，比较有效。
#   3) abc 映射脚本 strash;dretime;map;stime——map 出面积，stime 出关键路径延迟
#      （零线负载/零负载电容的单元延迟估算，乐观绝对值，仅用于方案间相对比较）。
set -e
cd "$(dirname "$0")"
YOSYS="${YOSYS:-D:/oss-cad/yosys-native/bin/yosys.exe}"
LIB="D:/oss-cad/lib/Nangate45.lib"
mkdir -p build

SRCS="../fp8_e4m3_mul.v ../fp8_to_fp32.v ../fp32_add.v ../fp32_to_fp8.v ../fp32_mul.v ../fp32_scale2.v ../fp32_rsqrt.v ../fp32_recip.v ../fp32_exp.v ../mtx_array.v ../mtx_elem.v ../tensor_rf.v ../mtx_decoder.v ../core_top.v"

for MOD in fp8_e4m3_mul fp8_to_fp32 fp32_add fp32_to_fp8 fp32_mul fp32_scale2 fp32_rsqrt fp32_recip fp32_exp mtx_array mtx_elem tensor_rf mtx_decoder core_top; do
  echo "=== synth $MOD ==="
  "$YOSYS" -l "build/$MOD.log" -p "
    read_verilog $SRCS
    hierarchy -check -top $MOD
    proc
    flatten
    opt_expr
    opt_clean
    check
    opt
    wreduce
    alumacc
    opt
    fsm
    opt -fast
    memory_collect
    opt -fast
    memory_map
    opt -fast
    techmap
    opt -fast
    abc -liberty $LIB -script D:/oss-cad/abc_timing.script
    tee -o build/$MOD.stat stat -liberty $LIB
  " > /dev/null
  echo "--- $MOD done"
done
echo "all synthesized; run tools/parse_synth.py for the table"
