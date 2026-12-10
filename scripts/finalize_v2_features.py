"""
v2 正式特征集确认（只在 train/val，不碰 test）。

在已落盘的 212 列全特征上，比较几个"剥离元数据 + 加缺失指示"的候选，
定下既干净（无 ICULOS/HospAdmTime/Unit 选择偏倚）又高分的正式特征集。

判定标准：
  - 必须剥离 ICULOS / HospAdmTime / Unit1 / Unit2（选择偏倚代理，见 ablate_v3）
  - AUROC 优先，AUPRC 次之
  - 特征数适中、可解释（ Physiology + Age/Gender + 缺失指示）

运行：.venv/Scripts/python.exe scripts/finalize_v2_features.py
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

from config import LABEL, SUBJECT, MODEL_PARAMS, NUM_BOOST_ROUND, EARLY_STOPPING
from src.data.features import split_by_patient

EXP_DIR = ROOT / "data" / "challenge2019" / "processed" / "experiments"
full = pd.read_csv(EXP_DIR / "full_features.csv")
master = pd.read_csv(ROOT / "data" / "challenge2019" / "processed" / "challenge2019_dataset.csv")
tr, va, _te = split_by_patient(master)
ytr, yva = master.iloc[tr][LABEL].to_numpy(), master.iloc[va][LABEL].to_numpy()

cand = [c for c in full.columns if c not in (SUBJECT, LABEL)]
# 生理填充特征（历史 carry-forward，只用 t 之前），排除元数据
PHYS_FILL = [c for c in cand if c.endswith(("_fill", "_winmax")) and c not in
             ("Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS")]
MISS = [c for c in cand if c.endswith("_miss")]
DEMO = ["Age", "Gender"]

variants = {
    "A_fill+demographic":          PHYS_FILL + DEMO,
    "B_fill+miss+demographic":     PHYS_FILL + MISS + DEMO,
    "C_fill+miss(no demo)":        PHYS_FILL + MISS,
    "D_fill+miss+demographic+trend": PHYS_FILL + MISS + DEMO + [c for c in cand if c.endswith("_delta")],
}
FEATURE_SETS = {}
for k, v in variants.items():
    # 去重且保持顺序
    FEATURE_SETS[k] = list(dict.fromkeys(v))

print(f"val n={len(va)}  阳性率={yva.mean():.4f}\n")
print(f"{'variant':<38} {'nfeat':>5} {'iter':>5} {'AUROC':>7} {'AUPRC':>7}")
results = {}
for name, feats in FEATURE_SETS.items():
    dtrain = lgb.Dataset(full.iloc[tr][feats], label=ytr)
    dvalid = lgb.Dataset(full.iloc[va][feats], label=yva, reference=dtrain)
    model = lgb.train(
        dict(MODEL_PARAMS), dtrain, num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dvalid], valid_names=["valid"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(0)],
    )
    p = model.predict(full.iloc[va][feats])
    auc, ap = roc_auc_score(yva, p), average_precision_score(yva, p)
    results[name] = {"nfeat": len(feats), "iter": model.best_iteration,
                     "AUROC": round(float(auc), 4), "AUPRC": round(float(ap), 4),
                     "features": feats}
    print(f"{name:<38} {len(feats):>5} {model.best_iteration:>5} {auc:>7.4f} {ap:>7.4f}")

(EXP_DIR / "final_v2_candidates.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n[OK] 落盘 final_v2_candidates.json")
