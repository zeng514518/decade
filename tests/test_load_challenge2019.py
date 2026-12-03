"""Challenge 2019 loader 契约测试（不依赖真实数据下载，用合成 psv 片段）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import FEATURE_NAMES, LABEL, SUBJECT
from src.data.load_challenge2019 import COLS, _aggregate_window, _pick_index, _read_psv


def _toy_df(labels, seed=0) -> pd.DataFrame:
    """造一个符合 41 列结构的逐小时 psv。"""
    rng = np.random.default_rng(seed)
    n = len(labels)
    data = {}
    for c in COLS[:-1]:
        data[c] = rng.normal(60, 10, n) if c in ("HR", "MAP") else rng.normal(1, 0.2, n)
    data["Age"] = 70.0
    data["Gender"] = 1.0
    data["SepsisLabel"] = labels
    return pd.DataFrame(data)[COLS]


def test_columns_contract():
    assert len(COLS) == 41
    assert COLS[-1] == "SepsisLabel"
    assert "Lactate" in COLS and "WBC" in COLS and "Creatinine" in COLS
    assert "UrineOutput" not in COLS  # 官方无尿量列


def test_pick_index_positive_no_leak():
    # onset 在 hour 10（label 从 10 起为 1）；index 应为首次 1 的行
    labels = [0] * 10 + [1] * 8
    df = _toy_df(labels)
    idx = _pick_index(df, window=6)
    assert idx == 10
    # 观察窗 [4,10) 全为 label=0，无泄漏
    assert set(df.iloc[max(0, idx - 6):idx]["SepsisLabel"].values) == {0}


def test_pick_index_skip_too_early():
    labels = [1] * 10  # onset 太早，观察窗不足
    assert _pick_index(_toy_df(labels), window=6) is None


def test_pick_index_negative_midpoint():
    labels = [0] * 20
    idx = _pick_index(_toy_df(labels), window=6)
    assert idx == 10  # 中点
    assert idx >= 6    # 有完整观察窗


def test_aggregate_window_shape_and_urine_nan():
    df = _toy_df([0] * 12, seed=1)
    row = _aggregate_window(df, index=8, window=6)
    assert set(row) == set(FEATURE_NAMES)
    assert np.isnan(row["urine_output_6h"])  # 官方无此列，显式 NaN
    assert np.isfinite(row["hr_mean_6h"])
    assert row["age"] == 70.0
    assert row["gender"] == 1.0


def test_aggregate_window_max_vs_mean():
    df = _toy_df([0] * 12, seed=2)
    df.loc[2:7, "Temp"] = 39.5
    df.loc[2:7, "HR"] = 130.0
    row = _aggregate_window(df, index=8, window=6)
    assert row["temp_max_6h"] == pytest.approx(39.5)
    assert row["hr_mean_6h"] == pytest.approx(130.0)


def test_row_has_subject_and_label_cols():
    from src.data.load_challenge2019 import process_one
    df = _toy_df([0] * 10 + [1] * 4)
    tmp = Path(__file__).parent / "_toy_challenge" / "training_setA"
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "p999999.psv"
    df.to_csv(p, sep="|", index=False)
    try:
        row = process_one(p)
        assert row is not None
        assert SUBJECT in row and LABEL in row
        assert row[SUBJECT] == "training_setA__p999999"
        assert row[LABEL] == 1
    finally:
        p.unlink(missing_ok=True)
