"""
严格 gap 特征消融（2026-11-30，11.30 指令 A）。

补 M-C11 的最后一个近似：11-29 用「窗内缺失比例 *_miss」近似「距上次测量小时数」，
本脚本从原始 psv **逐例严格重算** gap——预警时刻 t 的观察窗起点 lo=t-6 之前，
每个生理列最后一个非 NaN 测量位置 j，gap = lo - j（小时数）；从未测过给哨兵 9999。

三组对照（同 seed=42、同 MODEL_PARAMS、同早停，只有特征集不同）：
  1. full70            —— 70 特征参照（与 11-29 同口径重训，不覆盖旧产物）
  2. full70_plus_gap34 —— 全量 + 严格 gap34，看 *_fill 的 gain 是否仍残留
  3. gap36             —— 34×gap + Age/Gender，纯「距上次测量」探针（对照 miss36）

裁决：若加 gap 后 *_fill 的 gain 占比仍高、AUROC 不降 → 严格判据满足；
      若 gap 解释掉大部分 gain → 反向裁决，补诚实披露。

**纪律**：只用 train/val；重建切分并与已落盘 test_indices.npy 做硬一致性断言，
测试集 5866 例只读 subject 做身份断言，不读其 psv、不训练、不评估。
产物只写 ablation/strict_gap/，不覆盖 11-29 消融产物与 v2 主产物。

用法：
  .venv/Scripts/python.exe scripts/strict_gap_ablation.py
"""
import json
import os
import shutil
import sys
import tempfile
import time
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
                    TEST_INDICES_PATH, HORIZON_HOURS)
from src.data.features import load_data, split_by_patient
from src.data.load_challenge2019 import RAW_DIR, _pick_index, _read_psv

OUT_DIR = ROOT / "models" / "artifacts" / "challenge2019_v2" / "ablation" / "strict_gap"
GAP_COLS = [f"{c}_gap" for c in V2_SENSOR_COLS]
DEMO = ["Age", "Gender"]
SENTINEL = 9999.0  # 从未测过该指标：显式大哨兵值，文档说明

GROUPS = {
    "full70": V2_FEATURE_NAMES,
    "full70_plus_gap34": V2_FEATURE_NAMES + GAP_COLS,
    "gap36": GAP_COLS + DEMO,
}


def _save_model(model, path: Path) -> None:
    """LightGBM C 层在 Windows 中文路径写文件会失败，走 ASCII 临时路径中转。"""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "model.txt"
        model.save_model(str(p))
        shutil.copyfile(p, path)


def _psv_path(subject: str) -> Path:
    """subject 编码 = p.parent.name + '__' + p.stem（见 load_challenge2019_v2.py）。"""
    set_name, stem = subject.split("__", 1)
    return RAW_DIR / set_name / (stem + ".psv")


def _gap_one(subject: str, window: int) -> dict:
    """
    对单个 subject 从 psv 严格计算 gap。
    - idx = _pick_index(df, window) 找预警时刻 t
    - lo = max(0, idx - window)  观察窗起点
    - past = df.iloc[:lo]       严格早于观察窗（与 v2 回填同源）
    - 每个生理列取 past 内最后一个非 NaN 位置 j，gap = lo - j（小时）
    - 从未测过 → SENTINEL
    """
    df = _read_psv(_psv_path(subject))
    idx = _pick_index(df, window)
    if idx is None:
        # 理论上不会发生（v2 数据集已过滤掉 idx=None 的 subject）；
        # 防御性处理：全列哨兵，不让单例外中断整批。
        return {c: SENTINEL for c in GAP_COLS}
    lo = max(0, idx - window)
    past = df.iloc[:lo]
    out = {}
    for c in V2_SENSOR_COLS:
        s = pd.to_numeric(past[c], errors="coerce").values
        nz = np.flatnonzero(~np.isnan(s))
        if len(nz) == 0:
            out[f"{c}_gap"] = SENTINEL
        else:
            j = int(nz[-1])            # 最后一个非 NaN 的 0-based 行号
            out[f"{c}_gap"] = float(lo - j)  # 距上次测量小时数（>=1）
    return out


def main() -> None:
    if os.environ["MEDGUARD_DATASET"].strip().lower() != "challenge2019_v2":
        raise SystemExit("严格 gap 消融必须由 v2 数据集驱动，拒绝其他数据集")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    tr, va, te = split_by_patient(df)

    # 硬一致性断言：重建切分必须与训练时那一个测试集完全一致。
    saved_test = np.load(TEST_INDICES_PATH)
    assert np.array_equal(np.asarray(te, dtype=np.int64), saved_test.astype(np.int64)), \
        "重建切分与已落盘测试集不一致，拒绝继续（防止评估到别的测试集）"
    assert len(set(te) & (set(tr) | set(va))) == 0, "测试集与 train/val 有重叠"
    # 纪律：te 的 subject 仅供身份断言；下面只读取 tr/va 的 psv。
    need = set(df.iloc[tr][SUBJECT]) | set(df.iloc[va][SUBJECT])
    test_subjects = set(df.iloc[te][SUBJECT])
    assert not (need & test_subjects), "train/val 与 test 的 subject 有交叉"
    print(f"[OK] 切分身份一致：train={len(tr)} val={len(va)} test={len(te)}"
          f"（test subject 仅断言，不读 psv、不训练、不评估）", flush=True)

    # 逐例严格计算 gap（只 train/val 的 33235 例）。
    t0 = time.time()
    gap_map = {}
    all_subjects = df[SUBJECT].tolist()
    for i, sid in enumerate(all_subjects):
        if sid not in need:
            continue
        gap_map[sid] = _gap_one(sid, HORIZON_HOURS)
        if (i + 1) % 5000 == 0:
            print(f"  gap 计算 {i+1}/{len(all_subjects)}  {time.time()-t0:.0f}s", flush=True)
    assert len(gap_map) == len(need), f"gap 覆盖不足：{len(gap_map)}/{len(need)}"

    # 对齐回主数据集（按 subject 列，严格不按行号错位）。
    gap_df = pd.DataFrame.from_dict(gap_map, orient="index", columns=GAP_COLS)
    gap_df.index.name = SUBJECT
    df = df.merge(gap_df, left_on=SUBJECT, right_index=True, how="left")
    assert len(df) == len(all_subjects), "merge 后行数变化，拒绝继续"
    # 测试集行的 gap 保持 NaN（未读取其 psv），且不参与任何训练/评估。
    assert df.iloc[te][GAP_COLS].isna().all().all(), "测试集行出现 gap 值，违反纪律"

    # gap 统计：哨兵占比、中位数（只 train/val）。
    trva_gap = df.iloc[np.concatenate([tr, va])][GAP_COLS]
    gap_stats = {
        "sentinel_cells": int((trva_gap == SENTINEL).sum().sum()),
        "total_cells": int(trva_gap.size),
        "sentinel_share": round(float((trva_gap == SENTINEL).mean().mean()), 4),
        "median_gap_non_sentinel": round(float(
            trva_gap.where(trva_gap != SENTINEL).stack().median()), 2),
        "definition": "t=预警时刻(idx)，lo=max(0,t-6)，past=df[:lo]，"
                      "gap=lo-最后非NaN位置j（小时）；从未测过=9999",
    }
    print(f"[INFO] gap 统计：哨兵占比 {gap_stats['sentinel_share']:.4f} "
          f"非哨兵中位 {gap_stats['median_gap_non_sentinel']}h", flush=True)

    y_tr = df.iloc[tr][LABEL].astype(int)
    y_va = df.iloc[va][LABEL].astype(int)
    print(f"[INFO] 验证集 n={len(va)} 患病率={y_va.mean():.4f}（非主测试集，非主评估）", flush=True)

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
            "fill_gain_share": round(sum(gain[f"{c}_fill"] for c in V2_SENSOR_COLS
                                         if f"{c}_fill" in gain) / total_gain, 4)
                               if any(f"{c}_fill" in gain for c in V2_SENSOR_COLS) else 0.0,
            "gap_gain_share": round(sum(gain[f"{c}_gap"] for c in V2_SENSOR_COLS
                                        if f"{c}_gap" in gain) / total_gain, 4)
                              if any(f"{c}_gap" in gain for c in V2_SENSOR_COLS) else 0.0,
            "top10_gain": sorted(gain.items(), key=lambda kv: -kv[1])[:10],
        }
        _save_model(model, OUT_DIR / f"model_{name}.txt")
        print(f"  {name:18s} n={len(feats):3d} best_iter={model.best_iteration:3d} "
              f"AUROC={results[name]['AUROC']:.4f} AUPRC={results[name]['AUPRC']:.4f} "
              f"fill_gain={results[name]['fill_gain_share']:.3f} "
              f"gap_gain={results[name]['gap_gain_share']:.3f}", flush=True)

    payload = {
        "question": "M-C11 严格判据: *_fill 是否主要编码「距上次测量小时数」捷径",
        "dataset": "challenge2019_v2",
        "scope": "验证集（n=5865），非主测试集，非主评估，非榜单",
        "split": {"train": len(tr), "val": len(va), "test_identity_asserted_only": len(te)},
        "seed": SEED,
        "control_variable": "34 个 *_gap = 严格距上次测量小时数（从 psv 逐例重算，哨兵 9999=从未测过）",
        "gap_stats": gap_stats,
        "groups": results,
        "seed_note": "所有组同 seed=42、同 MODEL_PARAMS、同早停规则，只有特征集不同",
        "discipline": "测试集 5866 例只读 subject 做切分身份断言，未读其 psv、未训练、未评估",
    }
    (OUT_DIR / "strict_gap_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 结果已落盘：{OUT_DIR / 'strict_gap_results.json'}", flush=True)
    print("[OK] 全部模型在 ablation/strict_gap/，未覆盖 11-29 消融产物与 v2 主产物", flush=True)


if __name__ == "__main__":
    main()
