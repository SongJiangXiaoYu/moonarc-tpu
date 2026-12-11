# -*- coding: utf-8 -*-
"""Moonarc 基准框架：同一 Transformer block 的三条路径精度/吞吐/延迟测量。

对 FP32 参考 / FP8 fake-quant / MTX sim 三条路径：
  * 精度：两两余弦相似度 + 最大绝对误差 + RMS 误差；
  * 吞吐：tokens/s 与 matmul 次/s，延迟 ms/次（固定种子、可配参数、含预热）；
  * KV cache：增量 decode vs 全量重算一致性指标。

结果为结构化 JSON，落盘 sw/bench/results/（见 run_benchmark 的 results_dir）。
可重复性：权重/输入全部由 config.seed 经 numpy default_rng 派生，
同种子重跑得到逐 bit 相同的精度与 KV 指标（时序指标天然浮动）。
"""
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np

from moonarc_engine import (
    MATMULS_PER_BLOCK,
    BlockConfig,
    block_forward,
    cosine_similarity,
    decode_full_recompute,
    decode_incremental,
    decode_with_cache,
    make_inputs,
    make_weights,
)

SCHEMA = "moonarc-bench-v0.1"
BACKENDS = ("fp32", "fp8", "mtx")


@dataclass
class BenchConfig:
    seed: int = 1234
    d_model: int = 8
    d_ff: int = 8
    seq_len: int = 8
    activation: str = "silu"
    weight_scale: float = 0.5
    input_scale: float = 1.0
    repeats: int = 50
    warmup: int = 5
    results_dir: str | None = None

    def validate(self):
        if self.d_model != 8 or self.d_ff != 8:
            raise ValueError("bench 需要 d_model == d_ff == 8（MTX tile 对齐）")
        if not 1 <= self.seq_len <= 8:
            raise ValueError("seq_len must be in 1..8 (one MTX tile)")
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        if self.warmup < 0:
            raise ValueError("warmup must be >= 0")
        if self.activation not in ("silu", "gelu"):
            raise ValueError(f"unknown activation: {self.activation!r}")
        if self.weight_scale <= 0 or self.input_scale <= 0:
            raise ValueError("scales must be positive")
        return self


def default_results_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _pair_metrics(a, b):
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    diff = a64 - b64
    return {
        "cosine": cosine_similarity(a64, b64),
        "max_abs_err": float(np.max(np.abs(diff))),
        "rms_err": float(np.sqrt(np.mean(diff * diff))),
    }


def _time_path(cfg, w, x, backend):
    """预热后计时 repeats 次前向，返回时延/吞吐指标。"""
    for _ in range(cfg.warmup):
        block_forward(cfg_block(cfg), w, x, backend)
    samples = []
    for _ in range(cfg.repeats):
        t0 = time.perf_counter()
        block_forward(cfg_block(cfg), w, x, backend)
        samples.append(time.perf_counter() - t0)
    arr = np.asarray(samples, dtype=np.float64)
    mean_s = float(np.mean(arr))
    return {
        "latency_ms_mean": mean_s * 1e3,
        "latency_ms_std": float(np.std(arr)) * 1e3,
        "latency_ms_min": float(np.min(arr)) * 1e3,
        "tokens_per_s": cfg.seq_len / mean_s,
        "matmul_per_s": MATMULS_PER_BLOCK / mean_s,
        "repeats": cfg.repeats,
    }


def cfg_block(cfg):
    return BlockConfig(d_model=cfg.d_model, d_ff=cfg.d_ff, activation=cfg.activation)


def run_benchmark(config=None, **overrides):
    """跑基准并返回结果 dict；同时把 JSON 写入 results_dir。

    config: BenchConfig 或 dict；overrides 覆盖同名字段。
    """
    if config is None:
        cfg = BenchConfig()
    elif isinstance(config, dict):
        cfg = BenchConfig(**config)
    elif isinstance(config, BenchConfig):
        cfg = BenchConfig(**asdict(config))
    else:
        raise ValueError("config must be BenchConfig or dict")
    for key, val in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"unknown config field: {key!r}")
        setattr(cfg, key, val)
    cfg.validate()

    bcfg = cfg_block(cfg)
    w = make_weights(bcfg, seed=cfg.seed, scale=cfg.weight_scale)
    x = make_inputs(bcfg, cfg.seq_len, seed=cfg.seed, scale=cfg.input_scale)

    outs = {b: block_forward(bcfg, w, x, b) for b in BACKENDS}
    accuracy = {
        "fp8_vs_fp32": _pair_metrics(outs["fp8"], outs["fp32"]),
        "mtx_vs_fp32": _pair_metrics(outs["mtx"], outs["fp32"]),
        "mtx_vs_fp8": _pair_metrics(outs["mtx"], outs["fp8"]),
    }

    incr32 = decode_incremental(bcfg, w, x, "fp32")
    full32 = decode_full_recompute(bcfg, w, x, "fp32")
    incr8 = decode_incremental(bcfg, w, x, "fp8")
    full8 = decode_full_recompute(bcfg, w, x, "fp8")
    mtx_dec = decode_with_cache(bcfg, w, x)
    kv_cache = {
        "fp32_incremental_vs_full_max_abs": float(np.max(np.abs(incr32 - full32))),
        "fp8_incremental_vs_full_max_abs": float(np.max(np.abs(incr8 - full8))),
        "mtx_decode_vs_fp8_max_abs": float(np.max(np.abs(mtx_dec - incr8))),
        "mtx_decode_vs_fp32_cosine": cosine_similarity(mtx_dec, incr32),
    }

    throughput = {b: _time_path(cfg, w, x, b) for b in BACKENDS}

    result = {
        "schema": SCHEMA,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "accuracy": accuracy,
        "kv_cache": kv_cache,
        "throughput": throughput,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    validate_result(result)

    results_dir = cfg.results_dir or default_results_dir()
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    path = os.path.join(results_dir, f"bench-seed{cfg.seed}-s{cfg.seq_len}-{ts}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    result["result_file"] = path
    return result


def validate_result(d):
    """校验结果 dict 字段完整且类型/取值合理；不合法抛 ValueError。"""
    if not isinstance(d, dict):
        raise ValueError("result must be a dict")
    for key in ("schema", "timestamp_utc", "config", "accuracy", "kv_cache",
                "throughput", "environment"):
        if key not in d:
            raise ValueError(f"result missing {key!r}")
    if d["schema"] != SCHEMA:
        raise ValueError(f"bad schema: {d['schema']!r}")

    for key in ("seed", "d_model", "d_ff", "seq_len", "activation", "weight_scale",
                "input_scale", "repeats", "warmup", "results_dir"):
        if key not in d["config"]:
            raise ValueError(f"config missing {key!r}")

    for pair in ("fp8_vs_fp32", "mtx_vs_fp32", "mtx_vs_fp8"):
        m = d["accuracy"].get(pair)
        if not isinstance(m, dict):
            raise ValueError(f"accuracy missing {pair!r}")
        for k in ("cosine", "max_abs_err", "rms_err"):
            if k not in m or not isinstance(m[k], (int, float)):
                raise ValueError(f"accuracy[{pair}] missing numeric {k!r}")
        if not -1.0 <= m["cosine"] <= 1.0:
            raise ValueError(f"accuracy[{pair}].cosine out of range")
        if m["max_abs_err"] < 0 or m["rms_err"] < 0:
            raise ValueError(f"accuracy[{pair}] errors must be >= 0")

    for k in ("fp32_incremental_vs_full_max_abs", "fp8_incremental_vs_full_max_abs",
              "mtx_decode_vs_fp8_max_abs", "mtx_decode_vs_fp32_cosine"):
        if k not in d["kv_cache"] or not isinstance(d["kv_cache"][k], (int, float)):
            raise ValueError(f"kv_cache missing numeric {k!r}")
    if not -1.0 <= d["kv_cache"]["mtx_decode_vs_fp32_cosine"] <= 1.0:
        raise ValueError("kv_cache cosine out of range")

    for b in BACKENDS:
        t = d["throughput"].get(b)
        if not isinstance(t, dict):
            raise ValueError(f"throughput missing {b!r}")
        for k in ("latency_ms_mean", "latency_ms_std", "latency_ms_min",
                  "tokens_per_s", "matmul_per_s", "repeats"):
            if k not in t or not isinstance(t[k], (int, float)):
                raise ValueError(f"throughput[{b}] missing numeric {k!r}")
        if t["latency_ms_mean"] <= 0 or t["tokens_per_s"] <= 0 or t["matmul_per_s"] <= 0:
            raise ValueError(f"throughput[{b}] must be positive")

    for k in ("python", "numpy", "platform"):
        if not d["environment"].get(k):
            raise ValueError(f"environment missing {k!r}")
    return True
