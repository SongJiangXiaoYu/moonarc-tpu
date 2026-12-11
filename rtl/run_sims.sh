#!/usr/bin/env bash
# ============================================================================
# Moonarc C1 一键编译仿真脚本
#   用法: bash rtl/run_sims.sh
#   流程: 1) 生成黄金向量  2) iverilog 编译每个 tb  3) vvp 运行并汇总 PASS/FAIL
# ============================================================================
set -u

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# ---- Python（黄金向量生成，带 numpy） --------------------------------------
PY="<LOCAL_PATH>"
if [ ! -x "$PY" ]; then
    PY="$(command -v python || command -v python3 || true)"
fi

# ---- Icarus Verilog 12.0 ---------------------------------------------------
if [ -x "C:/iverilog/bin/iverilog.exe" ]; then
    IVERILOG="C:/iverilog/bin/iverilog.exe"
    VVP="C:/iverilog/bin/vvp.exe"
else
    IVERILOG="$(command -v iverilog)"
    VVP="$(command -v vvp)"
fi
if [ -z "${IVERILOG}" ] || [ -z "${VVP}" ]; then
    echo "ERROR: iverilog/vvp not found"
    exit 2
fi

echo "=============================================================="
echo "Moonarc MTX RTL simulation"
echo "  rtl dir : $DIR"
echo "  iverilog: $IVERILOG"
echo "=============================================================="

# ---- 1) 黄金向量 -----------------------------------------------------------
echo "--- generating golden vectors ---"
if [ -n "${PY}" ]; then
    "$PY" tools/gen_vectors.py || { echo "ERROR: gen_vectors.py failed"; exit 2; }
else
    echo "WARN: python not found; reusing existing tb/vectors/"
fi

mkdir -p build

# ---- 2) 编译 + 运行 --------------------------------------------------------
TBS="tb_fp8_e4m3_mul tb_fp32_add tb_fp32_mul tb_fp32_to_fp8 tb_fp8_to_fp32 tb_fp32_iter tb_fp32_exp tb_mtx_elem tb_tensor_rf tb_mtx_decoder tb_mtx_array tb_core_top"

RESULT_LOG=build/results.log
: > "$RESULT_LOG"

tb_pass=0
tb_fail=0

run_tb () {
    name="$1"
    shift
    echo ""
    echo "=== $name ==="
    if ! "$IVERILOG" -g2005 -Wall -o "build/$name.vvp" "$@"; then
        echo "TBRESULT $name FAIL compile-error"
        echo "$name COMPILE_FAIL" >> "$RESULT_LOG"
        tb_fail=$((tb_fail + 1))
        return
    fi
    out="$("$VVP" "build/$name.vvp" 2>&1)"
    echo "$out"
    line="$(echo "$out" | grep '^TBRESULT' | tail -n 1)"
    if echo "$line" | grep -q " PASS "; then
        echo "$name PASS" >> "$RESULT_LOG"
        tb_pass=$((tb_pass + 1))
    else
        echo "$name FAIL" >> "$RESULT_LOG"
        tb_fail=$((tb_fail + 1))
    fi
}

run_tb tb_fp8_e4m3_mul fp8_e4m3_mul.v     tb/tb_fp8_e4m3_mul.v
run_tb tb_fp32_add     fp32_add.v         tb/tb_fp32_add.v
run_tb tb_fp32_mul     fp32_mul.v         tb/tb_fp32_mul.v
run_tb tb_fp32_to_fp8  fp32_to_fp8.v      tb/tb_fp32_to_fp8.v
run_tb tb_fp8_to_fp32  fp8_to_fp32.v      tb/tb_fp8_to_fp32.v
run_tb tb_fp32_iter    fp32_scale2.v fp32_mul.v fp32_add.v fp32_rsqrt.v fp32_recip.v tb/tb_fp32_iter.v
run_tb tb_fp32_exp     fp32_scale2.v fp32_mul.v fp32_add.v fp32_exp.v tb/tb_fp32_exp.v
run_tb tb_mtx_elem     mtx_elem.v fp8_to_fp32.v fp8_e4m3_mul.v fp32_mul.v fp32_add.v fp32_to_fp8.v fp32_scale2.v fp32_rsqrt.v fp32_recip.v fp32_exp.v tb/tb_mtx_elem.v
run_tb tb_tensor_rf    tensor_rf.v        tb/tb_tensor_rf.v
run_tb tb_mtx_decoder  mtx_decoder.v      tb/tb_mtx_decoder.v
run_tb tb_mtx_array    mtx_array.v tensor_rf.v fp8_to_fp32.v fp8_e4m3_mul.v fp32_add.v fp32_to_fp8.v tb/tb_mtx_array.v
run_tb tb_core_top     core_top.v mtx_array.v mtx_elem.v fp8_to_fp32.v fp8_e4m3_mul.v fp32_add.v fp32_to_fp8.v fp32_mul.v fp32_scale2.v fp32_rsqrt.v fp32_recip.v fp32_exp.v tensor_rf.v mtx_decoder.v tb/tb_core_top.v

# ---- 3) 汇总 ---------------------------------------------------------------
echo ""
echo "=============================================================="
echo "SIM SUMMARY"
while read -r tname tresult; do
    printf "  %-18s %s\n" "$tname" "$tresult"
done < "$RESULT_LOG"
echo "--------------------------------------------------------------"
echo "TB PASS COUNT: $tb_pass / $((tb_pass + tb_fail))"
if [ "$tb_fail" -eq 0 ]; then
    echo "ALL TESTBENCHES PASSED"
else
    echo "FAILURES: $tb_fail"
fi
echo "=============================================================="

[ "$tb_fail" -eq 0 ] || exit 1
exit 0
