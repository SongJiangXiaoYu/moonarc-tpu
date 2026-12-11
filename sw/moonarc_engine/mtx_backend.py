# -*- coding: utf-8 -*-
"""MTX 路径：Transformer block -> moonarc_compiler 计算图 -> MTX 指令 -> moonarc_isa 执行。

把 block 切成 6 个 8x8-tile 子图（每子图 compile_graph 一次、Simulator 执行一次）：
    A: rmsnorm(x) -> h；q/k/v = h @ Wq/Wk/Wv
    B: scores_qk = q @ k^T
       （宿主回退：×1/sqrt(d_head)、因果掩码、padding 列掩码）
    C: softmax(scores) -> attn
    D: ctx = attn @ v；a = ctx @ Wo
    E: x2 = x + a；h2 = rmsnorm(x2)；f1 = h2 @ W1
       （宿主回退：逐元素激活 silu/gelu）
    F: f2 = g @ W2；out = x2 + f2

宿主回退说明：ISA v0.1 的 6 条指令 + BUILTIN(SOFTMAX/RMSNORM) 无逐元素激活与
比较指令，因此激活、1/sqrt(d) 缩放、掩码写入作为“宿主向量回退”在子图之间执行
（对应真实运行时把不支持算子下放到标量单元），其余计算全部是 MTX 指令序列，
且每个张量边界均经 E4M3 量化（编译期 _tile_hex / TCONV/TADD/TSTORE），
与 moonarc_engine.block._forward_fp8 的量化点逐级一致。

tile 化约束：d_model == d_ff == 8，序列 1 <= s <= 8（不足补零到 8x8 tile，
padding 行/列输出为 don't-care，掩码保证真实 token 不受影响）。
KV cache 自回归 decode 见 decode_with_cache（tile 化简化版，单 token/步）。
"""
import numpy as np

from moonarc_compiler import compile_graph
from moonarc_isa import Simulator
from moonarc_quant import decode_e4m3

from .block import BlockConfig, Weights, activation_fn, causal_mask

TILE = 8
TILE_BYTES = 64
NEG_FP8 = -448.0

# 每个 block 前向的 matmul 次数（q,k,v,qk^T,attn·v,out,mlp1,mlp2）
MATMULS_PER_BLOCK = 8


class MtxRunner:
    """子图编译 + 执行 + 结果读回的薄封装，统计指令数（供基准用）。"""

    def __init__(self):
        self.graphs_executed = 0
        self.instructions_executed = 0

    def run(self, nodes, inputs, outputs):
        """编译并执行一个子图，返回 {输出张量名: (8,8) float32}。"""
        image = compile_graph(nodes, inputs)
        sim = Simulator().load(image).run()
        self.graphs_executed += 1
        self.instructions_executed += len(image["program"])
        addrs = image["addresses"]
        return {name: self._read_tile(sim, addrs[name]) for name in outputs}

    @staticmethod
    def _read_tile(sim, addr):
        codes = sim.memory.read(addr, TILE_BYTES)
        vals = [decode_e4m3(c) for c in codes]
        return np.array(vals, dtype=np.float32).reshape(TILE, TILE)


def pad_to_tile(x, n_real):
    """(s,d) -> (8,8) 补零 tile；n_real 行之后为 padding（don't-care）。"""
    t = np.zeros((TILE, TILE), dtype=np.float32)
    t[:n_real, :] = np.asarray(x, dtype=np.float32)[:n_real, :]
    return t


def _check_tile_cfg(cfg, w, n_tokens):
    cfg.validate()
    if cfg.d_model != TILE or cfg.d_ff != TILE:
        raise ValueError(
            f"MTX path needs d_model == d_ff == {TILE} (tile aligned), "
            f"got d_model={cfg.d_model} d_ff={cfg.d_ff}")
    for name in ("q", "k", "v", "o"):
        arr = getattr(w, name)
        if np.asarray(arr).shape != (TILE, TILE):
            raise ValueError(f"weight {name} shape {arr.shape} != ({TILE}, {TILE})")
    if np.asarray(w.w1).shape != (TILE, TILE) or np.asarray(w.w2).shape != (TILE, TILE):
        raise ValueError("w1/w2 must be (8,8) for the MTX path")
    if not 1 <= n_tokens <= TILE:
        raise ValueError(f"MTX path supports 1..{TILE} tokens per tile, got {n_tokens}")


def mtx_block_forward(cfg, w, x):
    """完整 block 的 MTX 前向（s <= 8）。返回 (s, d_model) float32（E4M3 可表示）。"""
    x32 = np.asarray(x, dtype=np.float32)
    _check_tile_cfg(cfg, w, x32.shape[0])
    n = x32.shape[0]
    runner = MtxRunner()

    xt = pad_to_tile(x32, n)
    a_graph = runner.run(
        [
            {"op": "rmsnorm", "inputs": ["x"], "output": "h"},
            {"op": "matmul", "inputs": ["h", "Wq"], "output": "q"},
            {"op": "matmul", "inputs": ["h", "Wk"], "output": "k"},
            {"op": "matmul", "inputs": ["h", "Wv"], "output": "v"},
        ],
        {"x": xt, "Wq": w.q, "Wk": w.k, "Wv": w.v},
        ["q", "k", "v"],
    )
    q, k, v = a_graph["q"], a_graph["k"], a_graph["v"]

    b = runner.run(
        [{"op": "matmul", "inputs": ["q", "kT"], "output": "scores_qk"}],
        {"q": q, "kT": k.T},
        ["scores_qk"],
    )["scores_qk"]

    # 宿主回退：缩放 + 因果/padding 掩码（写回 tile 时重新 E4M3 量化，-448 精确）
    scores = causal_mask(b * np.float32(cfg.score_scale), n, NEG_FP8)

    attn = runner.run(
        [{"op": "softmax", "inputs": ["scores"], "output": "attn"}],
        {"scores": scores},
        ["attn"],
    )["attn"]

    a = runner.run(
        [
            {"op": "matmul", "inputs": ["attn", "v"], "output": "ctx"},
            {"op": "matmul", "inputs": ["ctx", "Wo"], "output": "a"},
        ],
        {"attn": attn, "v": v, "Wo": w.o},
        ["a"],
    )["a"]

    e = runner.run(
        [
            {"op": "add", "inputs": ["x", "a"], "output": "x2"},
            {"op": "rmsnorm", "inputs": ["x2"], "output": "h2"},
            {"op": "matmul", "inputs": ["h2", "W1"], "output": "f1"},
        ],
        {"x": xt, "a": a, "W1": w.w1},
        ["x2", "f1"],
    )
    x2, f1 = e["x2"], e["f1"]

    # 宿主回退：逐元素激活（silu/gelu），结果在下个子图入口被 E4M3 量化
    g = activation_fn(cfg, f1).astype(np.float32)

    out = runner.run(
        [
            {"op": "matmul", "inputs": ["g", "W2"], "output": "f2"},
            {"op": "add", "inputs": ["x2", "f2"], "output": "out"},
        ],
        {"g": g, "W2": w.w2, "x2": x2},
        ["out"],
    )["out"]
    return out[:n, :].copy()


def decode_with_cache(cfg, w, x):
    """MTX tile 化 KV cache 自回归 decode（s <= 8，单 token/步）。

    每步：
      1) 子图 A'：rmsnorm(token) -> q_i/k_i/v_i（取 tile 第 0 行），k_i/v_i 入 cache；
      2) 子图 B'：scores = q_i_padded @ K_cache^T_padded（tile 第 0 行 = 真实分数）；
         宿主回退：缩放 + 把 cache 之外的列掩码为 -448；
      3) 子图 C'：SOFTMAX（tile 行语义，掩码列 exp 下溢为 0，不进归一化）；
      4) 子图 D'：ctx = attn @ V_cache_padded；a = ctx @ Wo（第 0 行真实）；
      5) 子图 E'/F'：残差 + rmsnorm + MLP + 激活（宿主回退）+ 第二残差。
    返回 (s, d_model) float32，与全量重算一致性由 tests 保证。
    """
    x32 = np.asarray(x, dtype=np.float32)
    _check_tile_cfg(cfg, w, x32.shape[0])
    n = x32.shape[0]
    runner = MtxRunner()
    outs = []
    cache_k = np.zeros((0, TILE), dtype=np.float32)
    cache_v = np.zeros((0, TILE), dtype=np.float32)

    for i in range(n):
        token = x32[i:i + 1, :]                       # (1, d)
        xt = pad_to_tile(token, 1)

        a = runner.run(
            [
                {"op": "rmsnorm", "inputs": ["x"], "output": "h"},
                {"op": "matmul", "inputs": ["h", "Wq"], "output": "q"},
                {"op": "matmul", "inputs": ["h", "Wk"], "output": "k"},
                {"op": "matmul", "inputs": ["h", "Wv"], "output": "v"},
            ],
            {"x": xt, "Wq": w.q, "Wk": w.k, "Wv": w.v},
            ["q", "k", "v"],
        )
        qi = a["q"][0:1, :]
        ki = a["k"][0:1, :]
        vi = a["v"][0:1, :]
        cache_k = np.concatenate([cache_k, ki], axis=0)   # KV 拼接
        cache_v = np.concatenate([cache_v, vi], axis=0)
        t = cache_k.shape[0]

        # tile 化 K^T / V cache：行 0..t-1 有效，其余补零
        kt = np.zeros((TILE, TILE), dtype=np.float32)
        kt[:, :t] = cache_k.T
        vp = np.zeros((TILE, TILE), dtype=np.float32)
        vp[:t, :] = cache_v
        q_pad = np.zeros((TILE, TILE), dtype=np.float32)
        q_pad[0:1, :] = qi

        scores = runner.run(
            [{"op": "matmul", "inputs": ["q", "kT"], "output": "scores_qk"}],
            {"q": q_pad, "kT": kt},
            ["scores_qk"],
        )["scores_qk"]
        # 宿主回退：缩放 + 掩码 cache 之外的列（以及所有非第 0 行）
        s0 = scores * np.float32(cfg.score_scale)
        s0[0, t:] = NEG_FP8
        s0[1:, :] = NEG_FP8

        attn = runner.run(
            [{"op": "softmax", "inputs": ["scores"], "output": "attn"}],
            {"scores": s0},
            ["attn"],
        )["attn"]

        d = runner.run(
            [
                {"op": "matmul", "inputs": ["attn", "v"], "output": "ctx"},
                {"op": "matmul", "inputs": ["ctx", "Wo"], "output": "a_out"},
            ],
            {"attn": attn, "v": vp, "Wo": w.o},
            ["a_out"],
        )["a_out"]

        e = runner.run(
            [
                {"op": "add", "inputs": ["x", "a"], "output": "x2"},
                {"op": "rmsnorm", "inputs": ["x2"], "output": "h2"},
                {"op": "matmul", "inputs": ["h2", "W1"], "output": "f1"},
            ],
            {"x": xt, "a": d, "W1": w.w1},
            ["x2", "f1"],
        )
        x2, f1 = e["x2"], e["f1"]
        g = activation_fn(cfg, f1).astype(np.float32)

        out = runner.run(
            [
                {"op": "matmul", "inputs": ["g", "W2"], "output": "f2"},
                {"op": "add", "inputs": ["x2", "f2"], "output": "out"},
            ],
            {"g": g, "W2": w.w2, "x2": x2},
            ["out"],
        )["out"]
        outs.append(out[0:1, :].copy())

    return np.concatenate(outs, axis=0)
