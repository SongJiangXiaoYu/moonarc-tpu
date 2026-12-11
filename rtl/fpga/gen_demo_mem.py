# gen_demo_mem.py —— 生成 fpga_top 演示内存初始数据 demo_mem.hex
#   0x000..0x03F: tile A（8x8 FP8，行 i 全为 FP8(i+1)）
#   0x040..0x07F: tile B（单位阵，对角 FP8(1.0)=0x38）
#   0x080..0x0BF: 结果区（TSTORE 目标，复位为 0，期望 = A[i][j] = FP8(i+1)）
# FP8 E4M3 整数编码：1.0=0x38, 2.0=0x40, 3.0=0x44, 4.0=0x48,
#                    5.0=0x4C, 6.0=0x50, 7.0=0x54, 8.0=0x58
import os

FP8_INT = [0x38, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54, 0x58]

mem = [0] * 256  # 256 x 32bit = 1KB

# tile A 字节布局（行主序 8x8），按 32bit 小端字组装
a_bytes = []
for i in range(8):
    a_bytes += [FP8_INT[i]] * 8
# tile B：单位阵
b_bytes = []
for r in range(8):
    for c in range(8):
        b_bytes.append(0x38 if r == c else 0x00)

def pack_words(bs):
    ws = []
    for w in range(len(bs) // 4):
        ws.append(bs[4*w] | (bs[4*w+1] << 8) | (bs[4*w+2] << 16) | (bs[4*w+3] << 24))
    return ws

mem[0:16] = pack_words(a_bytes)     # 0x000..0x03F
mem[16:32] = pack_words(b_bytes)    # 0x040..0x07F
# 32..47 结果区保持 0

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_mem.hex")
with open(out, "w") as f:
    for w in mem:
        f.write(f"{w:08x}\n")
print("saved:", out, f"({len(mem)} words)")
