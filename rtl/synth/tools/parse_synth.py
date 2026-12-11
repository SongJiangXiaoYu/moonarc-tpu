# -*- coding: utf-8 -*-
"""解析 yosys 综合日志，生成 PPA 对比表（markdown）+ JSON。
用法: python parse_synth.py  （在 rtl/synth/ 目录下运行，读 build/*.log）
"""
import glob
import json
import os
import re

BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build")

ROWS = []


def parse_log(path):
    mod = os.path.splitext(os.path.basename(path))[0]
    txt = open(path, encoding="utf-8", errors="replace").read()
    # stime: WireLoad = "none"  Gates =  309 (...)  Cap = ...  Area = 300.85 (...)   Delay =   862.55 ps  (...)
    delay = None
    m = re.findall(r"Delay\s*=\s*([0-9.]+)\s*ps", txt)
    if m:
        delay = float(m[-1])
    gates = None
    m = re.findall(r"Gates\s*=\s*([0-9]+)", txt)
    if m:
        gates = int(m[-1])
    # stat -liberty: Number of cells: N ... Chip area for module '\x': 123.456
    cells = None
    m = re.findall(r"Number of cells:\s*([0-9]+)", txt)
    if m:
        cells = int(m[-1])
    area = None
    m = re.findall(r"Chip area for module[^:]*:\s*([0-9.]+)", txt)
    if m:
        area = float(m[-1])
    return {"module": mod, "cells": cells, "area_um2": area,
            "delay_ps": delay, "abc_gates": gates}


for p in sorted(glob.glob(os.path.join(BUILD, "*.log"))):
    ROWS.append(parse_log(p))

print(f"{'module':<16} {'cells':>8} {'area_um2':>12} {'delay_ps':>10} {'abcGates':>9} {'est_MHz':>9}")
for r in ROWS:
    fmax = 1e6 / r["delay_ps"] if r["delay_ps"] else None
    print(f"{r['module']:<16} {str(r['cells']):>8} {str(r['area_um2']):>12} "
          f"{str(r['delay_ps']):>10} {str(r['abc_gates']):>9} "
          f"{('%0.0f' % fmax) if fmax else '-':>9}")

with open(os.path.join(BUILD, "ppa.json"), "w") as f:
    json.dump(ROWS, f, indent=1)
print("saved build/ppa.json")
