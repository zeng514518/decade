"""
复现性加固测试（Claude 建议#2，2026-11-20 W1 第 1 晚）。

验证 evaluate.resolve_test_indices() 的三条路径：
  1. 落盘索引存在且与数据兼容 → 直接复用（mock 一个与 split_by_patient 不同的切分，
     断言返回的正是落盘那份，证明没走重切）；
  2. 落盘索引越界/长度与数据不符 → 抛 ValueError，绝不静默重切；
  3. 索引缺失 → 回退 split_by_patient（用 monkeypatch 断言确实调用了回退）。

不依赖模型文件与真实数据——测的是索引解析逻辑本身。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import evaluate as ev  # noqa: E402


def _tiny_df(n=10):
    return pd.DataFrame({
        "subject_id": np.arange(n),
        "sepsis_label": np.resize([0, 1], n),
    })


def test_saved_indices_are_reused_not_resplit(tmp_path, monkeypatch):
    """索引文件存在时走复用路径：返回值 == 落盘内容，且不调用 split_by_patient。"""
    df = _tiny_df(10)
    saved = np.array([7, 3, 9, 1])  # 刻意不同于任何真实切分
    idx_file = tmp_path / "test_indices.npy"
    np.save(idx_file, saved)

    def _boom(*a, **k):
        raise AssertionError("不应调用 split_by_patient——落盘索引存在时必须直接复用")

    monkeypatch.setattr(ev, "split_by_patient", _boom)
    idx, source = ev.resolve_test_indices(df, indices_path=idx_file)

    assert np.array_equal(idx, saved), "未复用落盘索引"
    assert source.startswith("saved:"), source


def test_mismatched_indices_raise(tmp_path):
    """落盘索引越界（数据重生成后行数变少）→ 抛 ValueError，不静默重切。"""
    df = _tiny_df(5)  # 只有 5 行
    idx_file = tmp_path / "test_indices.npy"
    np.save(idx_file, np.array([1, 2, 99]))  # 99 越界

    with pytest.raises(ValueError, match="不符"):
        ev.resolve_test_indices(df, indices_path=idx_file)


def test_missing_indices_fall_back_with_source(tmp_path, monkeypatch):
    """索引缺失 → 回退重切，并标注来源（WARN 由 logging 输出，此处只验行为）。"""
    df = _tiny_df(10)
    fallback = np.array([0, 1, 2, 3])

    monkeypatch.setattr(ev, "split_by_patient", lambda d: (np.array([]), np.array([]), fallback))
    idx, source = ev.resolve_test_indices(df, indices_path=tmp_path / "none.npy")

    assert np.array_equal(idx, fallback)
    assert source.startswith("fallback:"), source
