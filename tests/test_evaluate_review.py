"""
严谨评估模块评审补充测试（CARD-04 Claude 评审产出，2026-11-19 验收并入）。

2026-11-19 三条问题均已修复，xfail(strict=True) 标记已移除、测试转正。
三条分别对应 docs/REVIEW_EVAL.md 的：重要#2 / 建议#4 / 建议#6：
  1. reliability 改为 Murphy 分箱均值版，与可靠性图同口径（选定评审方案 a）；
  2. calibration_table 末箱标签改为闭区间 [0.9,1.0]；
  3. subgroup_analysis 对 NaN age/gender 追加 unknown 行，不再两不靠漏掉。
保留为常规回归测试，防止后续改动让这些问题回归。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.evaluate import (
    brier_decomposition,
    calibration_table,
    subgroup_analysis,
    SUBJECT,
)


# 重要#2（已修复）：reliability 统一为 Murphy 分箱均值版 Σ n_k/N (p̄_k - o_k)^2，
# 与可靠性图和文档同口径，不再混入箱内预测方差。
def test_reliability_matches_murphy_bin_mean():
    # 两个等宽箱内预测有散布，箱内方差非零，两种定义会拉开差距
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.51, 0.55, 0.59, 0.61, 0.65, 0.69])
    b = brier_decomposition(y, p)
    # 10 箱等宽：p∈[0.5,0.6) → p̄=0.55, o=0；p∈[0.6,0.7) → p̄=0.65, o=1
    murphy = (3 / 6) * (0.55 - 0.0) ** 2 + (3 / 6) * (0.65 - 1.0) ** 2
    assert abs(b["reliability"] - murphy) < 1e-9


# 建议#4（已修复）：calibration_table 末箱标签改为闭区间 [0.9,1.0]，纳入 p=1.0。
def test_last_bin_label_is_closed():
    tbl = calibration_table(np.array([1.0]), np.array([1.0]), n_bins=10)
    assert tbl.iloc[0]["bin"] == "[0.9,1.0]"


# 建议#6（已修复）：subgroup_analysis 对缺失 age/gender 追加 unknown 行，覆盖全部样本。
def test_subgroup_partitions_nan_age():
    df = pd.DataFrame({
        "age": [50.0, np.nan, 70.0],
        "gender": [0, 1, 0],
        SUBJECT: [1, 2, 3],
    })
    y = np.array([0, 1, 0])
    p = np.array([0.1, 0.6, 0.2])
    res = subgroup_analysis(df, y, p, thr=0.5)
    age_rows = res[res["subgroup"].str.startswith("age_")]
    assert age_rows["n"].sum() == len(y)  # 当前 NaN 样本两不靠，和=2 而非 3
