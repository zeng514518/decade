"""
S-B5 补充诊断（OPEN_ISSUES）：跨中心「100% 源中心回训」口径对照。

背景：scripts/cross_center_v2.py 为了早停，在源中心内部再切 15% 作 internal_val，
实际只用 85% 源中心数据训练，与主结果「整源中心训练」口径不可比，gap 略被高估
（方向保守）。本脚本按 S-B5 判据补一条对照：读已落盘的 best_iteration，用该迭代数
在**整个源中心（100%，不再切 internal_val、不再早停）**重训，预测目标中心。

纪律（硬约束）：
- 与 cross_center_v2.py 同样先剔除主测试集 5866 例，并硬断言零患者重叠；
- **只做独立诊断**，产物写 ablation/cross_center_full_retrain.json，
  绝不覆盖 eval/cross_center_v2.json，主口径 0.7697 / 0.7588 一个数字不动；
- 不重新评估主测试集、不训练/改动 v1/v2 主模型、不新增数据集开关；
- 结果标注「验证性诊断、非主评估、非榜单」。

运行：MEDGUARD_DATASET=challenge2019_v2 .venv/Scripts/python.exe scripts/cross_center_full_retrain.py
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
                    EVAL_ARTIFACT_DIR, TEST_INDICES_PATH)
from src.data.features import load_data

df = load_data()

# ---- CARD-10 修复同款：跨中心必须剔除主测试集患者 ----
_test_pos = np.load(TEST_INDICES_PATH)
assert _test_pos.ndim == 1 and _test_pos.dtype.kind in "iu", "测试集索引格式异常"
_keep = np.ones(len(df), dtype=bool)
_keep[_test_pos] = False
_excluded = int((~_keep).sum())
_test_subjects = set(df.iloc[_test_pos][SUBJECT])
assert _excluded == len(_test_pos) == 5866, f"剔除数异常：{_excluded}"
df = df.iloc[_keep].reset_index(drop=True)
assert not (set(df[SUBJECT]) & _test_subjects), "跨中心数据仍含主测试集患者！"
assert len(df) == 33235, f"跨中心可用例数异常：{len(df)}"
print(f"[CARD-10 修复] 已剔除主测试集 {_excluded} 例；跨中心可用 {len(df)} 例，零重叠")

is_a = df[SUBJECT].str.startswith("training_setA__").to_numpy()

# 读落盘主口径的 best_iteration（只读，不重跑早停、不改主产物）
_cc = json.loads((EVAL_ARTIFACT_DIR / "cross_center_v2.json").read_text(encoding="utf-8"))
best_iter = {r["direction"]: int(r["best_iteration"]) for r in _cc["results"]}
baseline = {r["direction"]: r for r in _cc["results"]}


def run(train_mask, test_mask, tag):
    """用 best_iteration 在整个源中心重训（100%，无 early stopping），预测目标中心。"""
    Xtr, ytr = df.iloc[train_mask][FEATURE_NAMES], df.iloc[train_mask][LABEL]
    Xte, yte = df.iloc[test_mask][FEATURE_NAMES], df.iloc[test_mask][LABEL]
    rounds = best_iter[tag]
    dtr = lgb.Dataset(Xtr, label=ytr)
    model = lgb.train(dict(MODEL_PARAMS), dtr, num_boost_round=rounds)
    p = model.predict(Xte)
    b = baseline[tag]
    return {
        "direction": tag,
        "n_train_full": int(train_mask.sum()),
        "n_train_baseline_85pct": b["n_train"],
        "n_test": int(test_mask.sum()),
        "prevalence_test": round(float(yte.mean()), 4),
        "best_iteration_reused": rounds,
        "AUROC": round(float(roc_auc_score(yte, p)), 4),
        "AUPRC": round(float(average_precision_score(yte, p)), 4),
        "Brier": round(float(brier_score_loss(yte, p)), 4),
        "baseline_AUROC_85pct": b["AUROC"],
        "AUROC_delta_vs_baseline": round(float(roc_auc_score(yte, p)) - b["AUROC"], 4),
    }


def main():
    print("S-B5 补充诊断：100% 源中心回训（独立、非主评估）")
    results = [
        run(is_a, ~is_a, "A_train__B_test"),
        run(~is_a, is_a, "B_train__A_test"),
    ]
    for r in results:
        print(f"  {r['direction']:<16} n_train={r['n_train_full']:>5}  "
              f"iter={r['best_iteration_reused']:>3}  AUROC={r['AUROC']:.4f}  "
              f"(85% 口径 {r['baseline_AUROC_85pct']:.4f}, Δ={r['AUROC_delta_vs_baseline']:+.4f})")
    aurocs = [r["AUROC"] for r in results]
    summary = {
        "question": "S-B5：早停后仅用 85% 源中心训练，与主结果口径不可比；用 best_iter 在整个源中心重训后对照",
        "dataset": "challenge2019_v2",
        "scope": "验证性补充诊断，非主评估、非榜单；剔除主测试集 5866 例后 33235 例",
        "discipline": [
            "不覆盖 eval/cross_center_v2.json；主口径 0.7697 / 0.7588 零改动",
            "不重新评估主测试集、不改动 v1/v2 主模型、不新增数据集开关",
            "best_iteration 直接复用主产物落盘值，不重跑早停",
        ],
        "results": results,
        "AUROC_gap_full": round(float(max(aurocs) - min(aurocs)), 4),
        "AUROC_gap_baseline": _cc["AUROC_gap"],
        "note": "本表仅用于说明 S-B5 的口径差异量级，不得写入主结果表或作为对外性能数字。",
    }
    out = EVAL_ARTIFACT_DIR.parent / "ablation" / "cross_center_full_retrain.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 落盘 {out}（独立产物，未触碰主口径）")


if __name__ == "__main__":
    main()
