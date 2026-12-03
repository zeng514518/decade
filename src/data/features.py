"""
数据加载与切分。

MVP 阶段直接从合成 CSV 读；真实 MIMIC 到位后，只要输出同样的
(subject_id, *FEATURE_NAMES, sepsis_label) 结构，本模块其余代码不用动。

关键纪律：按 subject_id 分组切分，同一患者的所有样本必须落在同一集合，
否则指标虚高（面试高频追问点）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import (SEED, SYNTH_CSV, DATA_CSV, FEATURE_NAMES, LABEL, SUBJECT,
                    DATA_DIR, PROCESSED_DIR)


def load_data(path: Path | None = None) -> pd.DataFrame:
    # 默认读当前数据集（合成版=SYNTH_CSV；真实数据=challenge2019 CSV，由
    # MEDGUARD_DATASET 环境变量切换，见 config.py）。显式传 path 仍可覆盖。
    if path is None:
        path = DATA_CSV
    df = pd.read_csv(path)
    missing = set([SUBJECT, LABEL] + FEATURE_NAMES) - set(df.columns)
    if missing:
        raise ValueError(f"数据缺少字段：{sorted(missing)}")
    return df


def split_by_patient(df: pd.DataFrame, val_size=0.15, test_size=0.15):
    """按患者分组切分 train / val / test，返回三组索引。"""
    y = df[LABEL].values
    groups = df[SUBJECT].values

    # 先切出 test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    trainval_idx, test_idx = next(gss1.split(df, y, groups))

    df_tv = df.iloc[trainval_idx]
    # 相对 trainval 再切 val
    rel_val = val_size / (1.0 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=SEED)
    tr_rel, va_rel = next(gss2.split(df_tv, df_tv[LABEL].values, df_tv[SUBJECT].values))
    train_idx = trainval_idx[tr_rel]
    val_idx = trainval_idx[va_rel]

    _assert_no_overlap(df, train_idx, val_idx, test_idx)
    return train_idx, val_idx, test_idx


def _assert_no_overlap(df, train_idx, val_idx, test_idx):
    sets = [set(df.iloc[idx][SUBJECT]) for idx in (train_idx, val_idx, test_idx)]
    assert not (sets[0] & sets[1]), "train 与 val 有重叠患者！"
    assert not (sets[0] & sets[2]), "train 与 test 有重叠患者！"
    assert not (sets[1] & sets[2]), "val 与 test 有重叠患者！"
    print("[OK] 患者级切分校验通过：train/val/test 无重叠患者")


def xy(df: pd.DataFrame, idx=None):
    d = df if idx is None else df.iloc[idx]
    return d[FEATURE_NAMES], d[LABEL].astype(int)


if __name__ == "__main__":
    df = load_data()
    tr, va, te = split_by_patient(df)
    print(f"train={len(tr)} ({df.iloc[tr][LABEL].mean():.3f})  "
          f"val={len(va)} ({df.iloc[va][LABEL].mean():.3f})  "
          f"test={len(te)} ({df.iloc[te][LABEL].mean():.3f})")
