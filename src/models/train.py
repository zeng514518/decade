"""
训练 LightGBM 模型，并把三样东西落盘（推理端依赖它们）：
  1. model.txt         模型本体
  2. feature_list.json 训练时的特征顺序（防止推理列错位）
  3. threshold.json    在验证集上按目标灵敏度反推的决策阈值

同时在验证集/测试集上计算指标并画图。测试集只评估一次。
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import lightgbm as lgb
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, confusion_matrix, roc_curve,
                             precision_recall_curve)

from config import (SEED, FEATURE_NAMES, LABEL, MODEL_PARAMS, NUM_BOOST_ROUND,
                    EARLY_STOPPING, MODEL_PATH, FEATURE_LIST_PATH,
                    THRESHOLD_PATH, TEST_INDICES_PATH, FIGURE_DIR, DATASET, IS_REAL)

# 图表/日志口径：真实数据不再写 "synthetic, demo only"，但仍诚实标注"本地切分评估"。
_DATA_TAG = "Challenge 2019 (local split, not leaderboard)" if IS_REAL else "synthetic, demo only"
from src.data.features import load_data, split_by_patient, xy
from sklearn.metrics import recall_score, precision_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pick_threshold(y_true, prob, target_sensitivity=0.80):
    """
    在验证集上选阈值：在满足目标灵敏度的前提下，尽量提高精确率。
    真实项目应改为'报警负荷 ≤ 上限'约束（见 docs/03），此处是 MVP 简化版。
    """
    prec, rec, thr = precision_recall_curve(y_true, prob)
    # rec/prec 长度比 thr 多 1，截断对齐
    ok = np.where(rec[:-1] >= target_sensitivity)[0]
    if len(ok) == 0:
        return 0.5
    best = ok[np.argmax(prec[:-1][ok])]
    return float(thr[best])


def main():
    np.random.seed(SEED)
    df = load_data()
    # 2026-11-19 修复（ChatGPT 静态审查 P1-06）：placeholder 是全 0 的占位标签，
    # 只能用于管线连通性调试，绝不能当真实 Sepsis-3 标签进入正式训练。
    # 合成数据没有 label_source 列，不受影响；真实 MIMIC parquet 带该列，命中即拦截。
    if "label_source" in df.columns:
        placeholder_n = int(
            (df["label_source"].astype(str).str.strip().str.lower() == "placeholder").sum()
        )
        if placeholder_n:
            raise ValueError(
                f"拒绝训练：数据含 {placeholder_n} 行 label_source='placeholder'（占位标签，非临床标签）。"
                "请先重建带真实 Sepsis-3 标签的数据集；仅调试管线时可显式删除该列。"
            )
    tr, va, te = split_by_patient(df)

    # 复现性防线（Claude 建议#2，2026-11-20）：把测试集索引与模型/阈值同批落盘。
    # 此后 evaluate.py 必须复用这份索引，不再自己重切——即使数据重生成或 SEED 改动，
    # 评估看到的仍是训练时那一个测试集，守住"测试集只评估一次"。
    TEST_INDICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(TEST_INDICES_PATH, np.asarray(te, dtype=np.int64))
    print(f"[OK] 测试集索引已落盘：{TEST_INDICES_PATH}（n={len(te)}）")

    Xtr, ytr = xy(df, tr)
    Xva, yva = xy(df, va)
    Xte, yte = xy(df, te)

    # 特征顺序落盘 —— 这是推理端对齐的唯一依据
    FEATURE_LIST_PATH.write_text(json.dumps(FEATURE_NAMES, ensure_ascii=False, indent=2))

    dtrain = lgb.Dataset(Xtr[FEATURE_NAMES], label=ytr)
    dvalid = lgb.Dataset(Xva[FEATURE_NAMES], label=yva, reference=dtrain)
    model = lgb.train(
        MODEL_PARAMS, dtrain, num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dvalid], valid_names=["valid"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(50)],
    )
    # LightGBM 的 C 层在 Windows 下不支持中文路径写文件（中文目录会报
    # "not available for writes"）。先存到 ASCII 临时目录，再复制回项目。
    with tempfile.TemporaryDirectory() as _tmp:
        tmp_model = Path(_tmp) / "model.txt"
        model.save_model(str(tmp_model))
        shutil.copyfile(tmp_model, MODEL_PATH)
    print(f"[OK] 模型已保存：{MODEL_PATH}")

    # 阈值在验证集上定，测试集不参与任何选择
    val_prob = model.predict(Xva[FEATURE_NAMES])
    threshold = pick_threshold(yva, val_prob)
    # 建议#1（阈值口径透出）：把验证集在该阈值下的 sensitivity/precision 一并落盘，
    # 让 eval_summary.json 能证明 0.1547 不是拍脑袋，而是有口径、有验证集指标。
    val_pred = (val_prob >= threshold).astype(int)
    threshold_meta = {
        "threshold": threshold,
        "selected_on": "validation",
        "rule": "max precision subject to sensitivity>=0.80",
        "seed": SEED,
        "validation_sensitivity": round(float(recall_score(yva, val_pred, zero_division=0)), 4),
        "validation_precision": round(float(precision_score(yva, val_pred, zero_division=0)), 4),
        "validation_n": int(len(yva)),
    }
    THRESHOLD_PATH.write_text(json.dumps(threshold_meta, ensure_ascii=False, indent=2))

    # 测试集：只评估一次
    test_prob = model.predict(Xte[FEATURE_NAMES])
    metrics = {
        "AUROC": round(roc_auc_score(yte, test_prob), 4),
        "AUPRC": round(average_precision_score(yte, test_prob), 4),
        "Brier": round(brier_score_loss(yte, test_prob), 4),
        "prevalence": round(float(yte.mean()), 4),
        "threshold": round(threshold, 4),
        "best_iteration": model.best_iteration,
    }
    print(f"\n[测试集指标]（{_DATA_TAG}）")
    for k, v in metrics.items():
        print(f"  {k:>15}: {v}")

    # 画图
    fpr, tpr, _ = roc_curve(yte, test_prob)
    plt.figure(); plt.plot(fpr, tpr, label=f"AUC={metrics['AUROC']}")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title(f"ROC ({_DATA_TAG})"); plt.legend()
    plt.savefig(FIGURE_DIR / "roc.png", dpi=120); plt.close()

    prec, rec, _ = precision_recall_curve(yte, test_prob)
    plt.figure(); plt.plot(rec, prec, label=f"AP={metrics['AUPRC']}")
    plt.axhline(yte.mean(), ls="--", c="k", label="random")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"PR curve ({_DATA_TAG})"); plt.legend()
    plt.savefig(FIGURE_DIR / "pr.png", dpi=120); plt.close()

    cm = confusion_matrix(yte, (test_prob >= threshold).astype(int))
    print(f"  混淆矩阵(TN,FP,FN,TP)={cm.ravel().tolist()}")


if __name__ == "__main__":
    main()
