"""
复用已落盘的 full_features.csv，在 train/val 上比较 5 种特征构造方案。
绝不读取/评估测试集指标（只用 tr/va 索引）。

运行：.venv/Scripts/python.exe scripts/compare_feature_variants.py
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score

from config import SEED, LABEL, SUBJECT, MODEL_PARAMS, NUM_BOOST_ROUND, EARLY_STOPPING
from src.data.features import split_by_patient

EXP_DIR = ROOT / "data" / "challenge2019" / "processed" / "experiments"
full = pd.read_csv(EXP_DIR / "full_features.csv")
master = pd.read_csv(ROOT / "data" / "challenge2019" / "processed" / "challenge2019_dataset.csv")

assert len(full) == len(master)
assert (full[SUBJECT].values == master[SUBJECT].values).all(), "subject 顺序不对齐"
assert np.allclose(full[LABEL].values, master[LABEL].values), "标签不一致"

tr, va, _te = split_by_patient(master)
ytr, yva = master.iloc[tr][LABEL].to_numpy(), master.iloc[va][LABEL].to_numpy()

# v1: 原 11 特征（来自 master）
base_feats = [c for c in master.columns if c not in (SUBJECT, LABEL)]
# full 里所有候选列
cand = [c for c in full.columns if c not in (SUBJECT, LABEL)]
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]

variants = {
    "v1_base(11)":       base_feats,
    "v2_window(全列窗内聚合)": [c for c in cand if c.endswith(("_winmean", "_winmax", "_last")) and c not in STATIC] + STATIC,
    "v3_histfill(历史填充)":  [c for c in cand if c.endswith(("_fill", "_winmax")) and c not in STATIC] + STATIC,
    "v4_trend(加趋势)":      [c for c in cand if c.endswith(("_fill", "_delta")) and c not in STATIC] + STATIC,
    "v5_missind(加缺失指示)": [c for c in cand if c.endswith(("_fill", "_delta", "_miss")) and c not in STATIC] + STATIC,
}

print(f"val n={len(va)} 阳性率={yva.mean():.4f}\n")
print(f"{'variant':<28} {'nfeat':>5} {'iter':>5} {'AUROC':>7} {'AUPRC':>7}")
results = {}
for name, feats in variants.items():
    Xtr = full.iloc[tr][feats] if name != "v1_base(11)" else master.iloc[tr][feats]
    Xva = full.iloc[va][feats] if name != "v1_base(11)" else master.iloc[va][feats]
    dtrain = lgb.Dataset(Xtr, label=ytr)
    dvalid = lgb.Dataset(Xva, label=yva, reference=dtrain)
    model = lgb.train(
        dict(MODEL_PARAMS), dtrain, num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dvalid], valid_names=["valid"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(0)],
    )
    p = model.predict(Xva)
    auc, ap = roc_auc_score(yva, p), average_precision_score(yva, p)
    results[name] = {"nfeat": len(feats), "iter": model.best_iteration,
                     "AUROC": round(float(auc), 4), "AUPRC": round(float(ap), 4)}
    print(f"{name:<28} {len(feats):>5} {model.best_iteration:>5} {auc:>7.4f} {ap:>7.4f}")

(EXP_DIR / "variant_results.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n[OK] 结果落盘 {EXP_DIR / 'variant_results.json'}")
