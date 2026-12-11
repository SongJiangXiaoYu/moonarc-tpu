# -*- coding: utf-8 -*-
"""迷你 STA：在 yosys 映射后网表上追踪关键路径（cell 级）。
延迟模型：每个 cell 取 liberty timing 表最大 cell_rise/cell_fall 值（保守，比较用）。
用法: python trace_critical.py D:/oss-cad/core_top_mapped.json
"""
import json
import re
import sys
from collections import defaultdict

LIB = "D:/oss-cad/lib/Nangate45.lib"


def parse_liberty(path):
    """返回 {cell: {"dirs": {pin: "input"/"output"}, "delay": 最大单元延迟ns}}"""
    txt = open(path, encoding="utf-8", errors="replace").read()
    cells = {}
    # 逐 cell 块：cell (NAME) { ... }
    for cm in re.finditer(r"\bcell\s*\(\s*(\w+)\s*\)\s*\{", txt):
        name = cm.group(1)
        # 找配对的花括号块（从 cm.end()-1 开始）
        depth = 0
        i = cm.end() - 1
        while i < len(txt):
            if txt[i] == "{":
                depth += 1
            elif txt[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = txt[cm.end():i]
        dirs = {}
        max_delay = 0.0
        for pm in re.finditer(r"\bpin\s*\(\s*(\w+)\s*\)\s*\{", body):
            pname = pm.group(1)
            d = 0
            j = pm.end() - 1
            while j < len(body):
                if body[j] == "{":
                    d += 1
                elif body[j] == "}":
                    d -= 1
                    if d == 0:
                        break
                j += 1
            pbody = body[pm.end():j]
            dm = re.search(r"direction\s*:\s*(\w+)\s*;", pbody)
            dirs[pname] = dm.group(1) if dm else "input"
            for tm in re.finditer(r"(?:cell_rise|cell_fall)\s*\([^)]*\)\s*\{[^}]*?values\s*\((.*?)\);", pbody, re.S):
                vals = [float(v) for v in re.findall(r"[-+0-9.eE]+", tm.group(1))]
                if vals:
                    max_delay = max(max_delay, max(vals))
        cells[name] = {"dirs": dirs, "delay": max_delay}
    return cells


def main():
    jpath = sys.argv[1] if len(sys.argv) > 1 else "D:/oss-cad/core_top_mapped.json"
    lib = parse_liberty(LIB)
    design = json.load(open(jpath))
    mod = list(design["modules"].values())[0]
    cells = mod["cells"]
    netnames = mod.get("netnames", {})

    # net -> [(cellname, pinname)]  负载端；以及 driver
    loads = defaultdict(list)
    driver = {}
    port_dir = {}   # bit -> ("pi"/"po", name)
    for pname, p in mod["ports"].items():
        for b in p["bits"]:
            port_dir[b] = ("pi" if p["direction"] == "input" else "po", pname)

    cellinfo = {}
    for cname, c in cells.items():
        ctype = c["type"]
        info = lib.get(ctype)
        if info is None:
            # yosys 内部单元（$_DFF_*/$_SDFFE_* 等）：Q* 为输出，其余为输入
            dirs = {}
            for pin in c["connections"]:
                dirs[pin] = "output" if pin.startswith("Q") else "input"
            info = {"dirs": dirs, "delay": 0.0}
        cellinfo[cname] = (ctype, info["delay"])
        for pin, bits in c["connections"].items():
            direction = info["dirs"].get(pin, "input")
            for b in bits:
                if isinstance(b, str):   # 常量
                    continue
                if direction == "output":
                    driver[b] = (cname, pin)
                else:
                    loads[b].append((cname, pin))

    # 关键路径：拓扑最长路径（单元延迟之和），边界=PI/FF输出 -> PO/FF输入(D)
    # 时序单元（DFF/LATCH）作为路径边界，不穿越
    def is_seq(ctype):
        return ctype.startswith("$_") and ("DFF" in ctype or "DLH" in ctype or "DLL" in ctype) \
            or ("DFF" in ctype) or ("LATCH" in ctype) or ("DLH" in ctype) or ("DLL" in ctype)

    sys.setrecursionlimit(1000000)
    memo = {}

    def node_delay(bit):
        """以 bit 为驱动端，到任意路径边界的最长延迟"""
        if bit in memo:
            return memo[bit]
        memo[bit] = (0.0, None)  # 防环
        best = (0.0, None)
        for cname, pin in loads.get(bit, []):
            ctype, dly = cellinfo[cname]
            if is_seq(ctype):
                continue    # 路径在时序单元 D 输入处终止
            c = cells[cname]
            out_pins = [p for p in c["connections"]
                        if lib.get(ctype, {"dirs": {}})["dirs"].get(p) == "output"]
            for op in out_pins:
                for ob in c["connections"][op]:
                    if isinstance(ob, str):
                        continue
                    sub, _ = node_delay(ob)
                    cand = dly + sub
                    if cand > best[0]:
                        best = (cand, (cname, ctype, ob))
        memo[bit] = best
        return best

    # 找全局最差：从所有有驱动的 bit（PI + cell 输出）出发
    worst = (0.0, None, None)
    for b in driver:
        d, nxt = node_delay(b)
        if d > worst[0]:
            worst = (d, b, nxt)

    print(f"critical path delay (sum of max cell delays): {worst[0]:.2f} ns")
    # 起点驱动单元 / 终点负载（含真实层级名）
    b0 = worst[1]
    if b0 in driver:
        cn, pn = driver[b0]
        print(f"start: {cn}.{pn} ({cellinfo[cn][0]})")
        # 再上溯一级：找该起点 cell 的输入来源（PI/FF/常量）
        first = cells[cn]
        ftype = first["type"]
        for ipin, bits in first["connections"].items():
            if lib.get(ftype, {"dirs": {}})["dirs"].get(ipin) != "input":
                continue
            for ib in bits:
                if isinstance(ib, str):
                    print(f"  <- const {ib} on {ipin}")
                elif ib in port_dir:
                    print(f"  <- {port_dir[ib][0]}:{port_dir[ib][1]} on {ipin}")
                elif ib in driver:
                    dcn, dpn = driver[ib]
                    print(f"  <- {dcn}.{dpn} ({cellinfo[dcn][0]}) on {ipin}")
    # 回溯打印路径
    b = worst[1]
    chain = []
    d, nxt = memo.get(b, (0, None))
    last_bit = b
    while nxt:
        cname, ctype, ob = nxt
        chain.append((ctype, cname))
        last_bit = ob
        d, nxt = memo.get(ob, (0, None))
    end_hits = []
    for cn, pn in loads.get(last_bit, []):
        end_hits.append(f"{cn}.{pn} ({cellinfo[cn][0]})")
    if last_bit in port_dir:
        end_hits.append(f"PO:{port_dir[last_bit][1]}")
    print("end:", "; ".join(end_hits[:5]))
    print(f"path length: {len(chain)} cells")
    from collections import Counter
    cnt = Counter(t for t, _ in chain)
    print("cell type histogram on path:")
    for t, n in cnt.most_common(20):
        print(f"  {t}: {n}")
    print("first 20 cells on path (name <- type):")
    for t, n in chain[:20]:
        print(f"  {n} <- {t}")
    print("last 10 cells on path:")
    for t, n in chain[-10:]:
        print(f"  {n} <- {t}")


if __name__ == "__main__":
    main()
