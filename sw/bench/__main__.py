# -*- coding: utf-8 -*-
"""bench 命令行入口：python -m bench [--seed ...] [--seq-len ...] ..."""
import argparse
import json

from .runner import BenchConfig, run_benchmark


def main(argv=None):
    p = argparse.ArgumentParser(prog="bench", description="Moonarc block 基准")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--activation", choices=("silu", "gelu"), default="silu")
    p.add_argument("--results-dir", default=None)
    args = p.parse_args(argv)

    cfg = BenchConfig(
        seed=args.seed,
        seq_len=args.seq_len,
        repeats=args.repeats,
        warmup=args.warmup,
        activation=args.activation,
        results_dir=args.results_dir,
    )
    result = run_benchmark(cfg)
    summary = {
        "result_file": result["result_file"],
        "accuracy": result["accuracy"],
        "kv_cache": result["kv_cache"],
        "throughput": result["throughput"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
