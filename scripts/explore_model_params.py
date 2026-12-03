"""
探索实验：只在 train/val 上比较模型配置，绝不读取/评估测试集。

目的：量化"在现有 11 特征 + 严格 6h 预警设定下，纯模型/训练层面
还能榨出多少 AUROC"。结论用于判断 0.714 的瓶颈是模型还是特征。

运行：
    MEDGUARD_DATASET=challenge2019 .venv/Scripts/python.exe scripts/explore_model_params.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score

from config import (SEED, FEATURE_NAMES, LABEL, MODEL_PARAMS, NUM_BOOST_ROUND,
                    EARLY_STOPPING, DATASET)
from src.data.features import load_data, split_by_patient, xy

if DATASET != "challenge2019":
    raise SystemExit("本脚本只在 MEDGUARD_DATASET=challenge2019 下运行")


def main():
    np.random.seed(SEED)
    df = load_data()
    tr, va, _te = split_by_patient(df)
    Xtr, ytr = xy(df, tr)
    Xva, yva = xy(df, va)
    dtrain = lgb.Dataset(Xtr[FEATURE_NAMES], label=ytr)
    dvalid = lgb.Dataset(Xva[FEATURE_NAMES], label=yva, reference=dtrain)

    configs = {
        "baseline":            (dict(MODEL_PARAMS), NUM_BOOST_ROUND),
        "scale_pos_weight=2":  (dict(MODEL_PARAMS, scale_pos_weight=2), NUM_BOOST_ROUND),
        "scale_pos_weight=5":  (dict(MODEL_PARAMS, scale_pos_weight=5), NUM_BOOST_ROUND),
        "num_leaves=7":        (dict(MODEL_PARAMS, num_leaves=7, min_data_in_leaf=10), NUM_BOOST_ROUND),
        "num_leaves=31":       (dict(MODEL_PARAMS, num_leaves=31), NUM_BOOST_ROUND),
        "lr=0.02/600":         (dict(MODEL_PARAMS, learning_rate=0.02), 600),
        "lr=0.1/150":          (dict(MODEL_PARAMS, learning_rate=0.1), 150),
        "min_leaf=50":         (dict(MODEL_PARAMS, min_data_in_leaf=50), NUM_BOOST_ROUND),
    }
    print(f"val n={len(va)} 阳性率={yva.mean():.4f}\n")
    print(f"{'config':<22} {'iter':>5} {'AUROC':>7} {'AUPRC':>7}")
    for name, (params, nround) in configs.items():
        model = lgb.train(
            params, dtrain, num_boost_round=nround,
            valid_sets=[dvalid], valid_names=["valid"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(0)],
        )
        p = model.predict(Xva[FEATURE_NAMES])
        print(f"{name:<22} {model.best_iteration:>5} "
              f"{roc_auc_score(yva, p):>7.4f} {average_precision_score(yva, p):>7.4f}")


if __name__ == "__main__":
    main()
