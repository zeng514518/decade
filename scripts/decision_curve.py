"""
决策曲线分析（DCA）：验证集上 v2 模型 vs treat-all / treat-none 的 net benefit。

2026-11-29（11.29 指令 B）。**纪律**：只碰 train/val——重建切分后与已落盘
test_indices.npy 做硬一致性断言，测试集 5866 例全程不训练、不评估。
验证集参与过主模型早停，故本分析口径为"验证集、非主评估、非临床建议"。

用法：
  .venv/Scripts/python.exe scripts/decision_curve.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MEDGUARD_DATASET", "challenge2019_v2")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import LABEL, TEST_INDICES_PATH, FIGURE_DIR
from src.data.features import load_data, split_by_patient
from src.models.predict import _load

OUT_JSON = ROOT / "models" / "artifacts" / "challenge2019_v2" / "ablation" / "decision_curve.json"
OUT_FIG = FIGURE_DIR / "decision_curve.png"


def net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    """NB = TP/N − FP/N × pt/(1−pt)。pt 为阈值概率（愿为一次真阳性承受的假阳性代价）。"""
    y = np.asarray(y).astype(int)
    pred = np.asarray(p) >= pt
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    n = len(y)
    return tp / n - (fp / n) * (pt / (1.0 - pt))


def main() -> None:
    df = load_data()
    tr, va, te = split_by_patient(df)
    saved_test = np.load(TEST_INDICES_PATH)
    assert np.array_equal(np.asarray(te, dtype=np.int64), saved_test.astype(np.int64)), \
        "重建切分与已落盘测试集不一致，拒绝继续"
    # te 只用于上面的身份断言；下面只用 va。
    print(f"[OK] 切分身份一致：train={len(tr)} val={len(va)} test={len(te)}（test 仅断言，不评估）")

    model, feats, thr = _load()
    y = df.iloc[va][LABEL].astype(int).to_numpy()
    p = model.predict(df.iloc[va][feats])
    prevalence = float(y.mean())
    print(f"[INFO] 验证集 n={len(y)} 患病率={prevalence:.4f} 决策阈值={thr:.4f}")

    pts = np.linspace(0.005, 0.30, 60)
    nb_model = np.array([net_benefit(y, p, t) for t in pts])
    nb_all = np.array([prevalence - (1 - prevalence) * t / (1 - t) for t in pts])
    nb_none = np.zeros_like(pts)

    plt.figure(figsize=(9, 6))
    plt.plot(pts * 100, nb_model * 100, color="#C53030", lw=2.2, label="Model (v2, validation)")
    plt.plot(pts * 100, nb_all * 100, color="#2C5282", ls="--", lw=1.8, label="Treat all")
    plt.plot(pts * 100, nb_none * 100, color="#5A6779", ls=":", lw=1.8, label="Treat none")
    plt.axvline(thr * 100, color="#C05621", ls="-.", lw=1.4,
                label=f"Threshold = {thr:.4f}")
    plt.xlabel("Threshold probability (%)")
    plt.ylabel("Net benefit (per 100 patients)")
    plt.title("Decision Curve Analysis - v2 validation set (non-primary evaluation)")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=150)
    plt.close()
    print(f"[OK] 图已落盘：{OUT_FIG}")

    key_pts = [0.01, 0.02, round(float(thr), 4), 0.05, 0.10, 0.15, 0.20, 0.30]
    key_pts = sorted(set(key_pts))
    key_rows = []
    for t in key_pts:
        i = int(np.argmin(np.abs(pts - t)))
        key_rows.append({
            "threshold_probability": round(float(pts[i]), 4),
            "NB_model": round(float(nb_model[i]), 5),
            "NB_treat_all": round(float(nb_all[i]), 5),
            "NB_treat_none": 0.0,
        })

    payload = {
        "scope": "validation set (n=5865), non-primary evaluation, not clinical advice",
        "n_val": int(len(y)),
        "prevalence_val": round(prevalence, 4),
        "decision_threshold": round(float(thr), 4),
        "formula": "NB = TP/N - FP/N * pt/(1-pt)",
        "control_variable_note": "pt = threshold probability, cost-benefit ratio of FP to TP",
        "key_points": key_rows,
        "full_scan": [
            {"pt": round(float(t), 4), "model": round(float(a), 5),
             "treat_all": round(float(b), 5), "treat_none": 0.0}
            for t, a, b in zip(pts, nb_model, nb_all)
        ],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 数字表已落盘：{OUT_JSON}")
    for r in key_rows:
        print(f"  pt={r['threshold_probability']:.4f}  NB_model={r['NB_model']:+.5f}  "
              f"NB_all={r['NB_treat_all']:+.5f}")


if __name__ == "__main__":
    main()
