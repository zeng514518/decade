"""
Challenge 2019 v2（70 特征增强版）专属测试。

覆盖：
  1. V2 特征定义 70 列，config 与 loader 单一真相源一致。
  2. psv canonical 重建与缓存提取等价（可复现性）。
  3. 观察窗无未来信息：_featurize_one 的 fill 只用 index 之前的历史。
  4. v2 数据集存在、阳性率和 v1 一致、无 subject 重叠。

不依赖测试集指标（测试集只评估一次，此处不碰）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (V2_FEATURE_NAMES, V2_SENSOR_COLS, LABEL, SUBJECT,
                    HORIZON_HOURS, FEATURE_NAMES)
from src.data.load_challenge2019_v2 import (_featurize_one, OUT_CSV)
from src.data.load_challenge2019 import _read_psv, _pick_index, RAW_DIR


def test_v2_feature_definition():
    assert len(V2_SENSOR_COLS) == 34
    assert len(V2_FEATURE_NAMES) == 70
    assert V2_FEATURE_NAMES[-2:] == ["Age", "Gender"]
    assert "ICULOS" not in " ".join(V2_FEATURE_NAMES)
    assert "HospAdmTime" not in " ".join(V2_FEATURE_NAMES)
    assert "Unit1" not in " ".join(V2_FEATURE_NAMES)


def test_v2_dataset_shape_and_consistency():
    assert OUT_CSV.exists(), "v2 数据集未生成（先跑 build_dataset_v2）"
    d = pd.read_csv(OUT_CSV)
    assert list(d.columns) == [SUBJECT] + V2_FEATURE_NAMES + [LABEL]
    assert len(d) == 39101
    assert abs(d[LABEL].mean() - 0.0562) < 0.001
    assert d[SUBJECT].nunique() == len(d)  # 每 subject 1 行


def test_featurize_uses_only_past_for_fill():
    """构造人为序列：历史=100、窗内全 NaN、未来=999。
    fill 必须取历史末值 100，绝不能碰未来 999（零未来信息泄漏证明）。"""
    n = 20
    df = pd.DataFrame({c: np.linspace(1, n, n) for c in V2_SENSOR_COLS})
    df["SepsisLabel"] = 0
    df.loc[12:, "SepsisLabel"] = 1
    df["Age"] = 70
    df["Gender"] = 1
    # HR：历史(0..5)=100，观察窗(6..11)全 NaN，未来(12..19)=999
    df.loc[:, "HR"] = 999.0
    df.iloc[:6, df.columns.get_loc("HR")] = 100.0
    df.iloc[6:12, df.columns.get_loc("HR")] = np.nan
    out = _featurize_one(df, index=12, window=6)  # 窗=[6,12)，历史=[0,6)
    # 窗内全缺失 → winmax=NaN
    assert np.isnan(out["HR_winmax"])
    # fill 全部由历史末值 100 回填，均值=100；未来 999 绝不参与
    assert out["HR_fill"] == pytest.approx(100.0)
    assert out["HR_fill"] < 500  # 远小于未来值，硬证明零未来泄漏


def test_demographics_read_only_before_t():
    """CARD-10 S 级：Age/Gender 只读 t 之前；t 之后变化不得影响特征。"""
    n = 20
    df = pd.DataFrame({c: np.zeros(n) for c in V2_SENSOR_COLS})
    df["Age"] = 70.0
    df["Gender"] = 1.0
    df.iloc[12:, df.columns.get_loc("Age")] = 99.0   # t=12 之后 Age 变（假想未来变化）
    df.iloc[12:, df.columns.get_loc("Gender")] = 0.0
    out = _featurize_one(df, index=12)
    assert out["Age"] == pytest.approx(70.0)   # 只读 t 之前，不吃未来 99
    assert out["Gender"] == pytest.approx(1.0)


def test_demographics_assert_on_nonconstant_past():
    """t 之前若 Age 非恒定（非静态人口学），应触发断言而非静默取首值。"""
    n = 20
    df = pd.DataFrame({c: np.zeros(n) for c in V2_SENSOR_COLS})
    df["Age"] = 70.0
    df["Gender"] = 1.0
    df.iloc[3, df.columns.get_loc("Age")] = 71.0   # t=12 之前 Age 变化
    with pytest.raises(AssertionError, match="Age 在 t 之前非恒定"):
        _featurize_one(df, index=12)


def test_canonical_psv_matches_dataset_cache():
    """psv canonical 重建（A、B 两中心各 40 例）应与落盘数据集逐元素一致。

    CARD-10 M-A3：原仅覆盖 A 集前 40 例，现扩到 A/B 双中心，避免 B 集特征
    语义漂移漏检。全量逐元素比对待发布流程用 canonical 重建保证（见
    REPRODUCIBILITY.md）；此处轻量抽检两中心。
    """
    if not OUT_CSV.exists():
        pytest.skip("v2 数据集未生成")
    files = (sorted((RAW_DIR / "training_setA").glob("p*.psv"))[:40]
             + sorted((RAW_DIR / "training_setB").glob("p*.psv"))[:40])
    rows, sids = [], []
    for p in files:
        df = _read_psv(p)
        if len(df) < HORIZON_HOURS + 1:
            continue
        idx = _pick_index(df, HORIZON_HOURS)
        if idx is None:
            continue
        r = _featurize_one(df, idx)
        r[SUBJECT] = p.parent.name + "__" + p.stem
        r[LABEL] = int(df.iloc[idx]["SepsisLabel"])
        rows.append(r)
        sids.append(r[SUBJECT])
    canon = pd.DataFrame(rows)[V2_FEATURE_NAMES + [LABEL]].to_numpy(dtype=float)
    cache = pd.read_csv(OUT_CSV).set_index(SUBJECT).loc[sids, V2_FEATURE_NAMES + [LABEL]].to_numpy(dtype=float)
    assert canon.shape == cache.shape
    assert np.isclose(canon, cache, equal_nan=True).all()


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
