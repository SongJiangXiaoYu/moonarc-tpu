# -*- coding: utf-8 -*-
"""Moonarc 基准框架（sw/bench）：三条路径（FP32/FP8/MTX sim）的精度与吞吐测量。

用法：
    python -m bench --seed 1234 --seq-len 8 --repeats 50
结果 JSON 落盘 sw/bench/results/。
"""
from .runner import (
    BACKENDS,
    SCHEMA,
    BenchConfig,
    default_results_dir,
    run_benchmark,
    validate_result,
)

__all__ = [
    "BenchConfig",
    "run_benchmark",
    "validate_result",
    "default_results_dir",
    "BACKENDS",
    "SCHEMA",
]
