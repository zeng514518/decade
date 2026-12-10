"""
M-C11 测量偏倚捷径消融（2026-11-29，11.29 指令 A）。

问题：v2 的 34 个 `*_fill`（历史回填）是否主要编码"最近测过没测过"这一
护理强度捷径，而非真实生理信号？

五组对照（同一 train/val，同一超参与早停）：
  1. full70          —— 70 特征参照（重训，确定性 seed=42，用于同口径对比）
  2. winmax36        —— 34 个 *_winmax + Age/Gender（只用窗内实测）
  3. fill36          —— 34 个 *_fill   + Age/Gender（只用历史回填）
  4. miss36          —— 34 个 *_miss   + Age/Gender（纯测量强度代理，捷径探针）
  5. full70+miss34   —— 全量 + 显式控制变量，看 *_fill 的 gain 是否仍残留

**纪律**：只用 train/val；重建切分后与已落盘 test_indices.npy 做硬一致性断言，
但绝不读取测试行做训练或评估；不覆盖 v2 主产物，结果写 ablation/ 子目录。

`*_miss` 定义来自 explore_feature_variants.py：`s.isna().mean()`（观察窗内缺失比例）。
它等价于"测量强度代理"，但不是严格的"距上次测量小时数"——见结果文档的局限说明。

用法：
  .venv/Scripts/python.exe scripts/ablate_measurement_bias.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# 必须在 import config 之前锁定数据集，防止串到合成版/其他数据集。
os.environ.setdefault("MEDGUARD_DATASET", "challenge2019_v2")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from config import (SEED, LABEL, SUBJECT, MODEL_PARAMS, NUM_BOOST_ROUND,
                    EARLY_STOPPING, V2_SENSOR_COLS, V2_FEATURE_NAMES,
                    TEST_INDICES_PATH)
from src.data.features import load_data, split_by_patient

OUT_DIR = ROOT / "models" / "artifacts" / "challenge2019_v2" / "ablation"
CACHE_CSV = ROOT / "data" / "challenge2019" / "processed" / "experiments" / "full_features.csv"
MISS_COLS = [f"{c}_miss" for c in V2_SENSOR_COLS]
WINMAX_COLS = [f"{c}_winmax" for c in V2_SENSOR_COLS]
FILL_COLS = [f"{c}_fill" for c in V2_SENSOR_COLS]
DEMO = ["Age", "Gender"]

GROUPS = {
    "full70": V2_FEATURE_NAMES,
    "winmax36": WINMAX_COLS + DEMO,
    "fill36": FILL_COLS + DEMO,
    "miss36": MISS_COLS + DEMO,
    "full70_plus_miss": V2_FEATURE_NAMES + MISS_COLS,
}


def _save_model(model, path: Path) -> None:
    """LightGBM C 层在 Windows 中文路径写文件会失败，走 ASCII 临时路径中转。"""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "model.txt"
        model.save_model(str(p))
        shutil.copyfile(p, path)


def main() -> None:
    if os.environ["MEDGUARD_DATASET"].strip().lower() != "challenge2019_v2":
        raise SystemExit("消融必须由 v2 数据集驱动，拒绝其他数据集")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    tr, va, te = split_by_patient(df)

    # 硬一致性断言：重建的切分必须与训练时那一个测试集完全一致。
    saved_test = np.load(TEST_INDICES_PATH)
    assert np.array_equal(np.asarray(te, dtype=np.int64), saved_test.astype(np.int64)), \
        "重建切分与已落盘测试集不一致，拒绝继续（防止评估到别的测试集）"
    assert len(set(te) & (set(tr) | set(va))) == 0, "测试集与 train/val 有重叠"
    # 纪律：te 只用于上面的身份断言，下面所有训练/评估只用 tr / va。
    print(f"[OK] 切分身份一致：train={len(tr)} val={len(va)} test={len(te)}（test 仅断言，不评估）")

    cache = pd.read_csv(CACHE_CSV, usecols=[SUBJECT] + MISS_COLS)
    if len(cache) != len(df) or not np.array_equal(cache[SUBJECT].values, df[SUBJECT].values):
        raise ValueError("实验缓存的 subject 顺序/数量与主数据集不一致，拒绝使用")
    df = pd.concat([df, cache[MISS_COLS].reset_index(drop=True)], axis=1)

    y_tr = df.iloc[tr][LABEL].astype(int)
    y_va = df.iloc[va][LABEL].astype(int)
    print(f"[INFO] 验证集 n={len(va)} 患病率={y_va.mean():.4f}（非主测试集，非主评估）")

    results = {}
    for name, feats in GROUPS.items():
        Xtr = df.iloc[tr][feats]
        Xva = df.iloc[va][feats]
        dtrain = lgb.Dataset(Xtr, label=y_tr)
        dvalid = lgb.Dataset(Xva, label=y_va, reference=dtrain)
        model = lgb.train(
            MODEL_PARAMS, dtrain, num_boost_round=NUM_BOOST_ROUND,
            valid_sets=[dvalid], valid_names=["valid"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(0)],
        )
        p = model.predict(Xva)
        gain = dict(zip(feats, [float(x) for x in model.feature_importance("gain")]))
        total_gain = sum(gain.values()) or 1.0
        results[name] = {
            "n_features": len(feats),
            "best_iteration": int(model.best_iteration),
            "AUROC": round(float(roc_auc_score(y_va, p)), 4),
            "AUPRC": round(float(average_precision_score(y_va, p)), 4),
            "Brier": round(float(brier_score_loss(y_va, p)), 4),
            "fill_gain_share": round(sum(gain[f] for f in FILL_COLS) / total_gain, 4)
                               if any(f in gain for f in FILL_COLS) else 0.0,
            "winmax_gain_share": round(sum(gain[f] for f in WINMAX_COLS) / total_gain, 4)
                                 if any(f in gain for f in WINMAX_COLS) else 0.0,
            "miss_gain_share": round(sum(gain[f] for f in MISS_COLS) / total_gain, 4)
                               if any(f in gain for f in MISS_COLS) else 0.0,
            "top10_gain": sorted(gain.items(), key=lambda kv: -kv[1])[:10],
        }
        _save_model(model, OUT_DIR / f"model_{name}.txt")
        print(f"  {name:18s} n={len(feats):3d} best_iter={model.best_iteration:3d} "
              f"AUROC={results[name]['AUROC']:.4f} AUPRC={results[name]['AUPRC']:.4f} "
              f"fill_gain={results[name]['fill_gain_share']:.3f}")

    payload = {
        "question": "M-C11: *_fill 是否主要编码测量强度捷径而非真实生理信号",
        "dataset": "challenge2019_v2",
        "scope": "验证集（n=5865），非主测试集，非主评估，非榜单",
        "split": {"train": len(tr), "val": len(va), "test_identity_asserted_only": len(te)},
        "seed": SEED,
        "control_variable": "34 个 *_miss = 观察窗内缺失比例 s.isna().mean()（测量强度代理）",
        "groups": results,
        "seed_note": "所有组同 seed=42、同 MODEL_PARAMS、同早停规则，只有特征集不同",
    }
    (OUT_DIR / "ablation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 结果已落盘：{OUT_DIR / 'ablation_results.json'}")
    print("[OK] 全部模型在 ablation/ 子目录，未覆盖 v2 主产物")


if __name__ == "__main__":
    main()
