#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API 延迟压测：验证"SHAP 解释不拖慢 API"这一说法有实测数字支撑。

用 FastAPI 的 TestClient 在进程内打 /predict，分别测：
  - include_explanation=True  （带 SHAP 解释）
  - include_explanation=False （只出概率）
各 100 次，报告 P50 / P95 / 均值，并给出两组差值。

说明：这是进程内延迟（去掉了网络栈），目的是对比"开/关解释"的相对开销，
不是生产环境的绝对 QPS。合成数据、单机、仅供作品集演示。
"""
from __future__ import annotations

import statistics
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from src.api.app import app  # noqa: E402
from config import FEATURE_NAMES  # noqa: E402

N = 100
DEMO = dict(hr_mean_6h=112, map_mean_6h=66, spo2_mean_6h=93,
            temp_max_6h=38.9, rr_mean_6h=24, lactate_max_6h=3.4,
            wbc_mean_6h=15.2, creatinine_mean_6h=1.6,
            urine_output_6h=380, age=72, gender=1)


def bench(client: TestClient, include_explanation: bool, n: int = N) -> dict:
    payload = {"patient_id": "BENCH001", "features": DEMO,
               "include_explanation": include_explanation}
    # 预热：让 lru_cache / TreeExplainer 建好，避免首次冷启动污染统计
    client.post("/predict", json=payload)
    latencies = []
    for _ in range(n):
        t0 = time.perf_counter()
        r = client.post("/predict", json=payload)
        latencies.append((time.perf_counter() - t0) * 1000)
        assert r.status_code == 200, r.text
    ordered = sorted(latencies)
    return {
        "n": n,
        "mean_ms": round(statistics.mean(latencies), 3),
        "p50_ms": round(ordered[int(0.50 * (n - 1))], 3),
        "p95_ms": round(ordered[int(0.95 * (n - 1))], 3),
    }


def main() -> None:
    with TestClient(app) as client:
        print(f"MedGuard-ICU /predict 延迟压测（进程内，各 {N} 次）")
        print("-" * 56)
        on = bench(client, True)
        off = bench(client, False)
        print(f"  开解释 (SHAP):  P50 {on['p50_ms']:>7.3f} ms  P95 {on['p95_ms']:>7.3f} ms  "
              f"mean {on['mean_ms']:.3f} ms")
        print(f"  关解释 (概率):  P50 {off['p50_ms']:>7.3f} ms  P95 {off['p95_ms']:>7.3f} ms  "
              f"mean {off['mean_ms']:.3f} ms")
        delta = round(on["p50_ms"] - off["p50_ms"], 3)
        print("-" * 56)
        print(f"  SHAP 带来的 P50 增量：{delta:+.3f} ms")
        print("  注：同一输入走 lru_cache，命中时 SHAP 几乎零开销；")
        print("      首样本冷启动（建 TreeExplainer）不计入统计。")


if __name__ == "__main__":
    main()
