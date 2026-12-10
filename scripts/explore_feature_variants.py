"""
探索实验（只在 train/val 上评估，绝不读取测试集指标）：
比较不同特征构造方案对 Challenge 2019 AUROC 的影响。

变体：
  v1_base        当前 11 特征，窗口内聚合（复现现有管线）
  v2_fullwindow  40 列全部纳入，窗口内 mean/max/last（论文式 40 特征）
  v3_histfill    v2 + 用窗口之前的历史值 carry-forward 填补窗口内缺失（只用过去）
  v4_trend       v3 + 趋势特征（后3h均值 - 前3h均值、线性斜率）
  v5_missind     v4 + 缺失指示位

运行：.venv/Scripts/python.exe scripts/explore_feature_variants.py
产物：data/challenge2019/processed/experiments/  （独立目录，不覆盖主数据）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score

from config import SEED, LABEL, SUBJECT, HORIZON_HOURS, MODEL_PARAMS, NUM_BOOST_ROUND, EARLY_STOPPING
from src.data.load_challenge2019 import COLS, _pick_index, RAW_DIR, OUT_CSV
from src.data.features import split_by_patient

EXP_DIR = ROOT / "data" / "challenge2019" / "processed" / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)

SENSOR_COLS = [c for c in COLS if c not in
               ("SepsisLabel", "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS")]
STATIC_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]


def build_row(df: pd.DataFrame, idx: int, w: int = HORIZON_HOURS) -> dict:
    """从 [idx-w, idx) 观察窗 + 更早历史构造所有候选特征。"""
    lo = max(0, idx - w)
    win = df.iloc[lo:idx]
    past = df.iloc[:lo]           # 严格早于观察窗，绝不用 index 及之后的数据
    out = {}

    for c in SENSOR_COLS:
        s = pd.to_numeric(win[c], errors="coerce")
        hist = pd.to_numeric(past[c], errors="coerce").dropna()
        filled = s.copy()
        # 只用过去的历史值 carry-forward（合法，非未来信息）
        if len(hist):
            filled = filled.fillna(float(hist.iloc[-1]))

        v = s.dropna()
        fv = filled.dropna()
        out[f"{c}_winmean"] = float(v.mean()) if len(v) else np.nan
        out[f"{c}_winmax"] = float(v.max()) if len(v) else np.nan
        out[f"{c}_last"] = float(s.iloc[-1]) if len(s) and pd.notna(s.iloc[-1]) else np.nan
        out[f"{c}_fill"] = float(fv.mean()) if len(fv) else np.nan
        # 趋势：后半窗均值 - 前半窗均值（只在窗内有值时算）
        if len(s) >= 4:
            half = len(s) // 2
            a, b = s.iloc[:half].mean(), s.iloc[half:].mean()
            out[f"{c}_delta"] = float(b - a) if pd.notna(a) and pd.notna(b) else np.nan
        else:
            out[f"{c}_delta"] = np.nan
        out[f"{c}_miss"] = float(s.isna().mean())

    for c in STATIC_COLS:
        series = pd.to_numeric(df[c], errors="coerce").dropna()
        out[c] = float(series.iloc[0]) if len(series) else np.nan

    out[LABEL] = int(df.iloc[idx]["SepsisLabel"])
    return out


def main():
    t0 = time.time()
    sub_dirs = [RAW_DIR / "training_setA", RAW_DIR / "training_setB"]
    rows = []
    files = []
    for sd in sub_dirs:
        files.extend(sorted(sd.glob("p*.psv")))
    print(f"[INFO] 处理 {len(files)} 个 psv ...", flush=True)
    for i, p in enumerate(files):
        df = pd.read_csv(p, sep="|")
        if len(df) < HORIZON_HOURS + 1:
            continue
        idx = _pick_index(df, HORIZON_HOURS)
        if idx is None:
            continue
        r = build_row(df, idx)
        r[SUBJECT] = p.parent.name + "__" + p.stem
        rows.append(r)
        if (i + 1) % 10000 == 0:
            print(f"  {i+1}/{len(files)}  {time.time()-t0:.0f}s", flush=True)

    full = pd.DataFrame(rows)
    full_csv = EXP_DIR / "full_features.csv"
    full.to_csv(full_csv, index=False)
    print(f"[OK] 全特征落盘 {full_csv}  shape={full.shape}  {time.time()-t0:.0f}s")

    # 用主 CSV 的 subject 顺序对齐（保证 tr/va 索引可直接复用）
    master = pd.read_csv(OUT_CSV)
    aligned = master[[SUBJECT]].merge(full, on=SUBJECT, how="left", validate="one_to_one")
    assert len(aligned) == len(master)
    assert (aligned[SUBJECT].values == master[SUBJECT].values).all()

    tr, va, _te = split_by_patient(master)
    ytr = master.iloc[tr][LABEL].to_numpy()
    yva = master.iloc[va][LABEL].to_numpy()

    base_feats = [c for c in master.columns if c not in (SUBJECT, LABEL)]
    variants = {
        "v1_base": base_feats,
        "v2_fullwindow": [c for c in aligned.columns if c.endswith(("_winmean", "_winmax", "_last")) and c != LABEL] + STATIC_COLS,
        "v3_histfill": [c for c in aligned.columns if c.endswith(("_fill", "_winmax", "_last")) and c != LABEL] + STATIC_COLS,
        "v4_trend": [c for c in aligned.columns if c.endswith(("_fill", "_delta", "_winmax")) and c != LABEL] + STATIC_COLS,
        "v5_missind": [c for c in aligned.columns if c != SUBJECT and c != LABEL],
    }

    print(f"\nval n={len(va)} 阳性率={yva.mean():.4f}")
    print(f"{'variant':<16} {'nfeat':>5} {'iter':>5} {'AUROC':>7} {'AUPRC':>7}")
    results = {}
    for name, feats in variants.items():
        feats = [f for f in feats if f in aligned.columns]
        Xtr = aligned.iloc[tr][feats]
        Xva = aligned.iloc[va][feats]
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
        print(f"{name:<16} {len(feats):>5} {model.best_iteration:>5} {auc:>7.4f} {ap:>7.4f}")

    (EXP_DIR / "variant_results.json").write_text(
        pd.Series(results).to_json(indent=2, force_ascii=False), encoding="utf-8")
    print(f"\n[OK] 结果落盘 {EXP_DIR / 'variant_results.json'}  总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
