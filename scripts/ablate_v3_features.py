"""
对 v3（历史填充方案）做剥离实验，验证 0.817 的提升是真信号还是选择偏倚。

重点怀疑：ICULOS / HospAdmTime / Unit1 / Unit2 这些"元数据"在阳性样本
（取 onset 前 6h，住院通常更久）与阴性样本（取中点）之间系统性不同，
模型可能学到"住院久=脓毒症"的捷径，而非生理信号。内部切分好看，
外部中心会崩。

只在 train/val 上评估，绝不读测试集。

【消歧注 · 2026-12-01】本脚本名里的 "v3" 指 11-26 阶段 2 探索期的
「历史填充方案」，是已被 DECISIONS.md §17.2 引用为证据链的有效历史实验；
与 12-01 仍待栖迟拍板的「v3 显式 gap 特征（距上次测量小时数）」同名不同事，
两者无任何代码或产物关联。本脚本不删除、不重命名、不标废弃（QA_AUDIT §十 P-02）。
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
META = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
physio_fill = [c for c in cand if c.endswith(("_fill", "_winmax")) and c not in META]

variants = {
    "v3_full(含全部元数据)":        physio_fill + META,
    "v3_no_ICULOS":                physio_fill + [c for c in META if c != "ICULOS"],
    "v3_no_ICU+HospAdm":           physio_fill + [c for c in META if c not in ("ICULOS", "HospAdmTime")],
    "v3_纯生理(Age/Gender)":        physio_fill + ["Age", "Gender"],
    "v3_纯生理无人口学":             physio_fill,
}

# 元数据分布差异诊断
print("[诊断] 阳性与阴性的元数据均值差异（train+val）:")
trva = np.concatenate([tr, va])
y = master.iloc[trva][LABEL].to_numpy()
for c in ["ICULOS", "HospAdmTime", "Age", "Unit1", "Unit2"]:
    v = full.iloc[trva][c].to_numpy()
    print(f"  {c:<14} 阳性={v[y==1].mean():8.2f}  阴性={v[y==0].mean():8.2f}")

print(f"\nval n={len(va)} 阳性率={yva.mean():.4f}\n")
print(f"{'variant':<30} {'nfeat':>5} {'iter':>5} {'AUROC':>7} {'AUPRC':>7}")
results = {}
for name, feats in variants.items():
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
                     "AUROC": round(float(auc), 4), "AUPRC": round(float(ap), 4)}
    print(f"{name:<30} {len(feats):>5} {model.best_iteration:>5} {auc:>7.4f} {ap:>7.4f}")

    if name == "v3_full(含全部元数据)":
        imp = sorted(zip(feats, model.feature_importance("gain")), key=lambda x: -x[1])[:15]
        print("  top15 gain:")
        for f, g in imp:
            print(f"    {f:<26} {g:>10.1f}")

(EXP_DIR / "ablate_v3_results.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n[OK] 结果落盘 {EXP_DIR / 'ablate_v3_results.json'}")
