"""
v2 跨中心验证（阶段 2 差异化重点）：A 集训练 → B 集测试，B 集训练 → A 集测试。

- 用 subject_id 前缀 training_setA__ / training_setB__ 区分两个医院系统。
- 这是独立诊断产物，不碰主测试集（主测试集已在 train.py 评估一次）。
- 报告 AUROC/AUPRC/Brier 与性能漂移，写入 cross_center_v2.json。

运行：MEDGUARD_DATASET=challenge2019_v2 .venv/Scripts/python.exe scripts/cross_center_v2.py
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from config import (SEED, LABEL, SUBJECT, FEATURE_NAMES, MODEL_PARAMS,
                    NUM_BOOST_ROUND, EARLY_STOPPING, EVAL_ARTIFACT_DIR,
                    TEST_INDICES_PATH)
from src.data.features import load_data

df = load_data()

# ---- CARD-10 B 级修复（2026-11-26）：跨中心必须剔除主测试集患者 ----
# 原实现用全量 A/B 集做 train/test，而主测试集（5866 例）的位置索引均匀混在
# A/B 里，导致"跨中心"既训练又测试了本应 hold-out 的患者——污染了
# "0.859 不是单中心过拟合"这条结论的证据链。这里用落盘的主测试集索引
# 做布尔掩码剔除，且不动主测试集本身的任何评估（test_indices.npy 只读）。
_test_pos = np.load(TEST_INDICES_PATH)
assert _test_pos.ndim == 1 and _test_pos.dtype.kind in "iu", "测试集索引格式异常"
_keep = np.ones(len(df), dtype=bool)
_keep[_test_pos] = False
_n_excluded = int((~_keep).sum())
_test_subjects = set(df.iloc[_test_pos][SUBJECT])
assert _n_excluded == len(_test_pos) == 5866, f"剔除数异常：{_n_excluded}"
df = df.iloc[_keep].reset_index(drop=True)
# 硬断言：跨中心数据集与主测试集零患者重叠
assert not (set(df[SUBJECT]) & _test_subjects), "跨中心数据仍含主测试集患者！"
print(f"[CARD-10 修复] 已剔除主测试集 {_n_excluded} 例；跨中心可用 {len(df)} 例，零重叠")

is_a = df[SUBJECT].str.startswith("training_setA__").to_numpy()


def run(train_mask, test_mask, tag):
    Xtr, ytr = df.iloc[train_mask][FEATURE_NAMES], df.iloc[train_mask][LABEL]
    Xte, yte = df.iloc[test_mask][FEATURE_NAMES], df.iloc[test_mask][LABEL]
    # 早停用训练集内部再切的一小块（不碰目标中心数据）
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(Xtr))
    n_val = max(1, int(0.15 * len(idx)))
    va, tr = idx[:n_val], idx[n_val:]
    dtr = lgb.Dataset(Xtr.iloc[tr], label=ytr.iloc[tr])
    dva = lgb.Dataset(Xtr.iloc[va], label=ytr.iloc[va], reference=dtr)
    model = lgb.train(
        dict(MODEL_PARAMS), dtr, num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dva], valid_names=["internal_val"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(0)],
    )
    p = model.predict(Xte)
    return {
        "direction": tag,
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "prevalence_test": round(float(yte.mean()), 4),
        "best_iteration": model.best_iteration,
        "AUROC": round(float(roc_auc_score(yte, p)), 4),
        "AUPRC": round(float(average_precision_score(yte, p)), 4),
        "Brier": round(float(brier_score_loss(yte, p)), 4),
    }


def main():
    print("v2 跨中心验证（A↔B，独立诊断，非主评估）")
    results = [
        run(is_a, ~is_a, "A_train__B_test"),
        run(~is_a, is_a, "B_train__A_test"),
    ]
    for r in results:
        print(f"  {r['direction']:<16} n={r['n_test']:>5}  "
              f"AUROC={r['AUROC']:.4f}  AUPRC={r['AUPRC']:.4f}  Brier={r['Brier']:.4f}")
    aurocs = [r["AUROC"] for r in results]
    summary = {
        "dataset": "challenge2019_v2",
        "note": "跨中心 A↔B 验证：独立诊断，非官方榜单、非主测试集评估。",
        "results": results,
        "AUROC_gap": round(float(max(aurocs) - min(aurocs)), 4),
    }
    out = EVAL_ARTIFACT_DIR / "cross_center_v2.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 落盘 {out}  AUROC 跨中心漂移={summary['AUROC_gap']:.4f}")


if __name__ == "__main__":
    main()
