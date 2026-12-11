# -*- coding: utf-8 -*-
"""ISA 模拟器 vs RTL 交叉对照驱动。

同一批「随机程序 + 随机内存」分别执行：
  1) sw/moonarc_isa 模拟器（语义权威，v0.2 含 TEWMUL/TRMSNORM/TSOFTMAX/TSCAL）
     -> 期望内存快照
  2) RTL (iverilog+vvp, tb_cross_check) -> 实际内存
逐 bit 比对。随机含边界码（0/NaN/饱和/次规格化/RNE tie）。
用法: python cross_check.py [n_cases]
      python cross_check.py --cases 20 --seed 1
黄金模型直接 import sw/moonarc_isa/simulator.py（sys.path 已挂 REPO/sw），
保证与语义权威逐 bit 一致（含 v0.2 四条元素级指令，ISA-Moonarc-v0.2.md §2.1.2/§2.1.3）。
"""
import argparse
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RTL = os.path.dirname(HERE)
REPO = os.path.dirname(RTL)
XCHK = os.path.join(RTL, "xchk")
sys.path.insert(0, os.path.join(REPO, "sw"))

from moonarc_isa.encoding import encode_instruction  # noqa: E402
from moonarc_isa.simulator import Simulator  # noqa: E402

IVERILOG = r"C:\iverilog\bin\iverilog.exe"
VVP = r"C:\iverilog\bin\vvp.exe"

EDGE_CODES = [0x00, 0x80, 0x7F, 0xFF, 0x7E, 0xFE, 0x01, 0x08, 0x38, 0xB8]
MEM_WORDS = 2048
BASE1, BASE2 = 0x1000, 0x1100


def rand_tile_bytes(rng):
    """64B 随机 tile，30% 概率取边界码。"""
    out = bytearray()
    for _ in range(64):
        if rng.random() < 0.30:
            out.append(rng.choice(EDGE_CODES))
        else:
            out.append(rng.randrange(256))
    return bytes(out)


def rand_program(rng):
    """随机 4-10 条合法指令序列（以 TSTORE 收尾保证结果可观测）。

    v0.2：加入 TEWMUL/TRMSNORM/TSOFTMAX/TSCAL，权重 30%（6 旧 : 4 新
    按 14:6 分配），老指令仍充分覆盖。TSCAL 的 C 组标量可为 0/NaN/边界值，
    TSOFTMAX 行可含 NaN/全 0（走 §2.1.3 边界语义）。
    """
    n = rng.randrange(4, 11)
    prog = []
    ops = ["TMMACC", "TZERO", "TCONV", "TADD", "TLOAD", "TSTORE",
           "TEWMUL", "TRMSNORM", "TSOFTMAX", "TSCAL"]
    weights = [3, 1, 2, 2, 3, 3, 2, 1, 1, 2]   # 旧 14 / 新 6（新 ~30%）
    for _ in range(n - 1):
        op = rng.choices(ops, weights=weights, k=1)[0]
        if op == "TMMACC":
            prog.append((op, [f"C{rng.randrange(4)}", f"T{rng.randrange(8)}",
                              f"T{rng.randrange(8)}"]))
        elif op == "TZERO":
            prog.append((op, [f"C{rng.randrange(4)}"]))
        elif op == "TCONV":
            prog.append((op, [f"T{rng.randrange(8)}", f"C{rng.randrange(4)}"]))
        elif op == "TADD":
            prog.append((op, [f"T{rng.randrange(8)}", f"T{rng.randrange(8)}",
                              f"T{rng.randrange(8)}"]))
        elif op == "TLOAD":
            base = rng.choice(["x1", "x2"])
            imm = rng.randrange(8) * 64  # 0..448，tile 对齐
            prog.append((op, [f"T{rng.randrange(8)}", base, imm]))
        elif op == "TSTORE":
            base = rng.choice(["x1", "x2"])
            imm = rng.randrange(8) * 64
            prog.append((op, [f"T{rng.randrange(8)}", base, imm]))
        elif op == "TEWMUL":   # Td, Ta, Tb（funct3=110, funct7=0）
            prog.append((op, [f"T{rng.randrange(8)}", f"T{rng.randrange(8)}",
                              f"T{rng.randrange(8)}"]))
        elif op in ("TRMSNORM", "TSOFTMAX"):   # Td, Ts（funct3=110, funct7=1/2）
            prog.append((op, [f"T{rng.randrange(8)}", f"T{rng.randrange(8)}"]))
        else:  # TSCAL: Td, Ts, Cs（funct3=111, funct7=0, rs2=Cs[1:0]）
            prog.append((op, [f"T{rng.randrange(8)}", f"T{rng.randrange(8)}",
                              f"C{rng.randrange(4)}"]))
    prog.append(("TSTORE", [f"T{rng.randrange(8)}", "x1", 448]))
    return prog


def run_isa_sim(prog, mem_bytes):
    sim = Simulator()
    mem_hex = {BASE1: mem_bytes[:512].hex(), BASE2: mem_bytes[512:].hex()}
    image = {
        "program": [{"op": op, "args": args} for op, args in prog],
        "memory": mem_hex,
        "entry_pc": 0,
        "xregs": {"x1": BASE1, "x2": BASE2},
    }
    sim.load(image)
    sim.run()
    return sim.memory.read(0, MEM_WORDS * 4)


def write_vectors(prog, mem_bytes, exp_bytes, n):
    os.makedirs(XCHK, exist_ok=True)
    words = [encode_instruction(op, args) for op, args in prog]
    with open(os.path.join(XCHK, "prog.txt"), "w") as f:
        for w in words:
            f.write(f"{w:08x}\n")
    with open(os.path.join(XCHK, "n.txt"), "w") as f:
        f.write(f"{n:08x}\n")

    def dump_mem(path, data):
        # data 是相对窗口基址 0 的字节图（0x1000/0x1100 处放 tile），
        # RTL mem 字 i 对应字节地址 4i（8KB 窗口）
        with open(path, "w") as f:
            for i in range(MEM_WORDS):
                w = int.from_bytes(data[i * 4:i * 4 + 4], "little")
                f.write(f"{w:08x}\n")

    window = bytearray(MEM_WORDS * 4)
    window[BASE1:BASE1 + 512] = mem_bytes[:512]
    window[BASE2:BASE2 + 512] = mem_bytes[512:]
    dump_mem(os.path.join(XCHK, "mem_init.txt"), bytes(window))
    dump_mem(os.path.join(XCHK, "mem_exp.txt"), exp_bytes)


def run_rtl():
    out = os.path.join(XCHK, "sim.out")
    # v0.2 元素级引擎 mtx_elem 依赖：fp32_exp/mul/recip/rsqrt/scale2
    srcs = ["core_top.v", "fp8_e4m3_mul.v", "fp32_add.v", "fp32_to_fp8.v",
            "mtx_array.v", "fp8_to_fp32.v", "tensor_rf.v", "mtx_decoder.v",
            "mtx_elem.v", "fp32_exp.v", "fp32_mul.v", "fp32_recip.v",
            "fp32_rsqrt.v", "fp32_scale2.v", "tb/tb_cross_check.v"]
    cmd = [IVERILOG, "-g2005", "-o", out] + srcs
    r = subprocess.run(cmd, cwd=RTL, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"iverilog failed:\n{r.stdout}\n{r.stderr}")
    r = subprocess.run([VVP, out], cwd=RTL, capture_output=True, text=True)
    return r.stdout


def parse_args():
    p = argparse.ArgumentParser(description="ISA sim vs RTL cross-check")
    p.add_argument("n_cases", nargs="?", type=int, default=None,
                   help="case 数（位置参数，兼容旧用法）")
    p.add_argument("--cases", type=int, default=None, help="case 数")
    p.add_argument("--seed", type=int, default=20261204, help="随机种子")
    a = p.parse_args()
    a.n_cases = a.cases if a.cases is not None else (
        a.n_cases if a.n_cases is not None else 20)
    return a


def main():
    args = parse_args()
    n_cases = args.n_cases
    rng = random.Random(args.seed)
    total = 0
    for case in range(n_cases):
        prog = rand_program(rng)
        mem_bytes = rand_tile_bytes(rng) * 16  # 1024B（覆盖两个基址区）
        exp_bytes = run_isa_sim(prog, mem_bytes)
        write_vectors(prog, mem_bytes, exp_bytes, len(prog))
        out = run_rtl()
        ok = "TBRESULT tb_cross_check PASS" in out
        total += ok
        status = "PASS" if ok else "FAIL"
        new_ops = ",".join(sorted({op for op, _ in prog
                                   if op in ("TEWMUL", "TRMSNORM",
                                             "TSOFTMAX", "TSCAL")}))
        print(f"case {case:02d}: {len(prog)} instrs -> {status}"
              + (f" [new: {new_ops}]" if new_ops else ""))
        if not ok:
            print(out[-2000:])
            print(f"FAILED prog: {prog}", file=sys.stderr)
            sys.exit(1)
    print(f"\nCROSS-CHECK: {total}/{n_cases} cases bit-exact "
          f"(seed={args.seed}, ISA-sim vs RTL, full 8KB memory compare)")
    sys.exit(0 if total == n_cases else 1)


if __name__ == "__main__":
    main()
