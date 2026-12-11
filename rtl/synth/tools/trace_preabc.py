# -*- coding: utf-8 -*-
"""pre-abc 网表关键路径追踪：单位延迟模型，单元名带 RTL 层级 → 定位源头。
用法: python trace_preabc.py D:/oss-cad/core_top_preabc.json
"""
import json
import sys
from collections import Counter, defaultdict

UNIT_DELAY = {
    "$_NOT_": 1, "$_BUF_": 1,
    "$_AND_": 1, "$_NAND_": 1, "$_OR_": 1, "$_NOR_": 1,
    "$_ANDNOT_": 1, "$_ORNOT_": 1,
    "$_XOR_": 2, "$_XNOR_": 2,
    "$_MUX_": 2, "$_AOI32_": 2, "$_OAI32_": 2,
    "$_AOI3_": 2, "$_OAI3_": 2, "$_AOI4_": 2, "$_OAI4_": 2,
}


def cell_delay(t):
    return UNIT_DELAY.get(t, 3)  # 未归类原语按 3


def is_seq(t):
    return ("DFF" in t) or ("DLH" in t) or ("DLL" in t) or ("LATCH" in t)


def main():
    jpath = sys.argv[1] if len(sys.argv) > 1 else "D:/oss-cad/core_top_preabc.json"
    mod = list(json.load(open(jpath))["modules"].values())[0]
    cells = mod["cells"]

    types = Counter(c["type"] for c in cells.values())
    print("cell types:", dict(types.most_common(15)))

    loads = defaultdict(list)
    driver = {}
    port_dir = {}
    for pname, p in mod["ports"].items():
        for b in p["bits"]:
            port_dir[b] = ("pi" if p["direction"] == "input" else "po", pname)

    def out_pins(ctype, conns):
        if is_seq(ctype):
            return [p for p in conns if p.startswith("Q")]
        return [p for p in conns if p in ("Y", "Q") or p.startswith("Q")]

    for cname, c in cells.items():
        for pin, bits in c["connections"].items():
            for b in bits:
                if isinstance(b, str):
                    continue
                if pin in out_pins(c["type"], c["connections"]):
                    driver[b] = (cname, pin)
                else:
                    loads[b].append((cname, pin))

    sys.setrecursionlimit(1000000)
    memo = {}

    def node_delay(bit):
        if bit in memo:
            return memo[bit]
        memo[bit] = (0.0, None)
        best = (0.0, None)
        for cname, pin in loads.get(bit, []):
            ctype = cells[cname]["type"]
            if is_seq(ctype):
                continue
            dly = cell_delay(ctype)
            for op in out_pins(ctype, cells[cname]["connections"]):
                for ob in cells[cname]["connections"][op]:
                    if isinstance(ob, str):
                        continue
                    sub, _ = node_delay(ob)
                    cand = dly + sub
                    if cand > best[0]:
                        best = (cand, (cname, ctype, ob))
        memo[bit] = best
        return best

    worst = (0.0, None, None)
    for b in driver:
        d, nxt = node_delay(b)
        if d > worst[0]:
            worst = (d, b, nxt)

    print(f"critical path (unit-delay): {worst[0]:.0f} units")
    b0 = worst[1]
    cn, pn = driver[b0]
    print(f"start: {cn} .{pn} ({cells[cn]['type']})")
    first = cells[cn]
    for ipin, bits in first["connections"].items():
        if ipin in out_pins(first["type"], first["connections"]):
            continue
        for ib in bits:
            if isinstance(ib, str):
                print(f"  <- const {ib} on {ipin}")
            elif ib in port_dir:
                print(f"  <- {port_dir[ib][0]}:{port_dir[ib][1]} on {ipin}")
            elif ib in driver:
                dcn, dpn = driver[ib]
                print(f"  <- {dcn} .{dpn} ({cells[dcn]['type']}) on {ipin}")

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
    for cn2, pn2 in loads.get(last_bit, []):
        end_hits.append(f"{cn2} .{pn2} ({cells[cn2]['type']})")
    if last_bit in port_dir:
        end_hits.append(f"PO:{port_dir[last_bit][1]}")
    print("end:", "; ".join(end_hits[:5]))
    print(f"path length: {len(chain)} cells")
    print("hierarchy names on path (first 25):")
    for t, n in chain[:25]:
        print(f"  {n} <- {t}")


if __name__ == "__main__":
    main()
