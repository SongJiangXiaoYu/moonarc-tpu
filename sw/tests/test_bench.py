# -*- coding: utf-8 -*-
"""bench 基准框架测试：JSON 结果字段完整性、可重复性、阈值与吞吐有效性。

精度阈值依据见 tests/test_moonarc_engine.py 模块 docstring（E4M3 RNE 误差
传播推导：cos > 0.99 量级）。可重复性：同一 seed 下精度/KV 指标必须逐 bit 相同
（权重/输入均由 default_rng(seed) 派生）；时序指标天然浮动，不参与对比。
"""
import json
import os
import shutil
import unittest

import numpy as np

from bench import BenchConfig, run_benchmark, validate_result
from bench.runner import default_results_dir


class TestBenchRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results_dir = os.path.join(default_results_dir(), "test-output")
        os.makedirs(cls.results_dir, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.results_dir, ignore_errors=True)

    def _run(self, **kw):
        kw.setdefault("results_dir", self.results_dir)
        kw.setdefault("repeats", 3)
        kw.setdefault("warmup", 1)
        return run_benchmark(BenchConfig(), **kw)

    def test_run_benchmark_writes_valid_json(self):
        res = self._run(seed=1234, seq_len=8)
        path = res["result_file"]
        self.assertTrue(os.path.isfile(path), "result JSON must be written")
        self.assertTrue(path.startswith(self.results_dir))
        with open(path, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        self.assertTrue(validate_result(loaded))
        for section in ("schema", "timestamp_utc", "config", "accuracy",
                        "kv_cache", "throughput", "environment"):
            self.assertIn(section, loaded)
        for pair in ("fp8_vs_fp32", "mtx_vs_fp32", "mtx_vs_fp8"):
            for key in ("cosine", "max_abs_err", "rms_err"):
                self.assertIn(key, loaded["accuracy"][pair])
        for b in ("fp32", "fp8", "mtx"):
            for key in ("latency_ms_mean", "latency_ms_std", "latency_ms_min",
                        "tokens_per_s", "matmul_per_s", "repeats"):
                self.assertIn(key, loaded["throughput"][b])
        for key in ("fp32_incremental_vs_full_max_abs", "fp8_incremental_vs_full_max_abs",
                    "mtx_decode_vs_fp8_max_abs", "mtx_decode_vs_fp32_cosine"):
            self.assertIn(key, loaded["kv_cache"])

    def test_benchmark_deterministic_accuracy_same_seed(self):
        r1 = self._run(seed=2026, seq_len=6)
        r2 = self._run(seed=2026, seq_len=6)
        self.assertEqual(r1["accuracy"], r2["accuracy"])
        self.assertEqual(r1["kv_cache"], r2["kv_cache"])
        self.assertEqual(r1["config"], r2["config"])

    def test_benchmark_accuracy_thresholds(self):
        res = self._run(seed=1234, seq_len=8)
        for pair in ("fp8_vs_fp32", "mtx_vs_fp32"):
            cos = res["accuracy"][pair]["cosine"]
            self.assertGreater(cos, 0.99, f"{pair} cos={cos}")
            self.assertGreaterEqual(res["accuracy"][pair]["max_abs_err"], 0.0)
        # MTX 与 FP8 张量边界量化点一致 -> 显著更紧
        self.assertGreater(res["accuracy"]["mtx_vs_fp8"]["cosine"], 0.999)

    def test_benchmark_throughput_fields_positive(self):
        res = self._run(seed=7, seq_len=8)
        for b in ("fp32", "fp8", "mtx"):
            t = res["throughput"][b]
            self.assertGreater(t["latency_ms_mean"], 0.0)
            self.assertGreaterEqual(t["latency_ms_std"], 0.0)
            self.assertGreater(t["tokens_per_s"], 0.0)
            self.assertGreater(t["matmul_per_s"], 0.0)
            self.assertEqual(t["repeats"], 3)

    def test_benchmark_kv_cache_metrics_reasonable(self):
        res = self._run(seed=42, seq_len=8)
        kv = res["kv_cache"]
        # 增量 vs 全量：fp32 仅 FP32 累加顺序差（<1e-5），fp8 至多 1 个 E4M3 ulp
        self.assertLess(kv["fp32_incremental_vs_full_max_abs"], 1e-5)
        self.assertLessEqual(kv["fp8_incremental_vs_full_max_abs"], 2.0 ** -3)
        self.assertLessEqual(kv["mtx_decode_vs_fp8_max_abs"], 2.0 ** -3)
        self.assertGreater(kv["mtx_decode_vs_fp32_cosine"], 0.99)

    def test_benchmark_rejects_invalid_config(self):
        with self.assertRaises(ValueError):
            self._run(seq_len=0)
        with self.assertRaises(ValueError):
            self._run(seq_len=9)
        with self.assertRaises(ValueError):
            self._run(repeats=0)
        with self.assertRaises(ValueError):
            self._run(activation="relu")
        with self.assertRaises(ValueError):
            run_benchmark(BenchConfig(d_model=16, d_ff=16), results_dir=self.results_dir)
        with self.assertRaises(ValueError):
            validate_result({"schema": "moonarc-bench-v0.1"})

    def test_validate_result_rejects_missing_fields(self):
        res = self._run(seed=5, seq_len=4)
        broken = json.loads(json.dumps({k: v for k, v in res.items()
                                        if k != "accuracy"}))
        with self.assertRaises(ValueError):
            validate_result(broken)


if __name__ == "__main__":
    unittest.main()
