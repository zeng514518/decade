"""
Challenge 2019 · v2 正式特征 loader（阶段 2 增强版）。

相对 v1（每 subject 11 特征、窗口内聚合）的改进（2026-11-26 实验证实）：
  - 用全部 34 个生理列，而非 8 个（乳酸/肌酐/WBC 在窗内缺测，但整个住院期测过）。
  - 窗内缺失用「t 之前的历史最后一个非 NaN 值」carry-forward 填补（只用过去，零未来信息）。
  - 剥离 ICULOS / HospAdmTime / Unit1 / Unit2（选择偏倚代理：阳性样本取 onset 前，
    住院通常更久；ablate_v3 实测剥离后 AUROC 不降反升 0.8205）。
  - 特征数 70 = 34 列 × {窗口最大值, 历史回填窗口均值} + Age + Gender。

合法边界（与 v1 相同的严格 6h 预警口径）：
  - 预警时刻 index = 首次 label=1 的行（官方已把标签前移 6h，即 t_sepsis-6）。
  - 观察窗 [index-6, index) 全在 label=0 段（无标签泄漏）。
  - 历史回填值取自 df[:index-6]，严格早于观察窗，不含 index 及之后任何信息。
  - 每 subject 1 行；患者级切分复用 features.split_by_patient。

隐私：只读本地 psv，不向任何外部服务发送。

复现：
  从 psv 重建（canonical，约 19 分钟）：python -m src.data.load_challenge2019_v2
  从实验缓存加速（等价，秒级）：build_dataset_v2(cache_csv=.../full_features.csv)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import (LABEL, SUBJECT, HORIZON_HOURS,
                    V2_SENSOR_COLS as SENSOR_COLS, V2_FEATURE_NAMES)
from src.data.load_challenge2019 import RAW_DIR, _pick_index, _read_psv

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR_V2 = ROOT / "data" / "challenge2019_v2" / "processed"
OUT_CSV = PROCESSED_DIR_V2 / "challenge2019_v2_dataset.csv"
CACHE_CSV = ROOT / "data" / "challenge2019" / "processed" / "experiments" / "full_features.csv"
DEMO_COLS = ["Age", "Gender"]

assert len(V2_FEATURE_NAMES) == 70, f"v2 特征数应为 70，实际 {len(V2_FEATURE_NAMES)}"


def _featurize_one(df: pd.DataFrame, index: int, window: int = HORIZON_HOURS) -> dict:
    """从单个 subject 的逐小时序列构造 v2 特征（严格只用 t 之前的信息）。"""
    lo = max(0, index - window)
    win = df.iloc[lo:index]
    past = df.iloc[:lo]  # 严格早于观察窗；历史回填只允许从这里取值
    out = {}
    for c in SENSOR_COLS:
        s = pd.to_numeric(win[c], errors="coerce")
        v = s.dropna()
        # 窗口最大值：窗内实测值的最大
        out[f"{c}_winmax"] = float(v.max()) if len(v) else np.nan
        # 历史回填窗口均值：窗内缺失用 t 之前的最后一个非 NaN 值顶替（只用过去）
        hist = pd.to_numeric(past[c], errors="coerce").dropna()
        filled = s.copy()
        if len(hist):
            filled = filled.fillna(float(hist.iloc[-1]))
        fv = filled.dropna()
        out[f"{c}_fill"] = float(fv.mean()) if len(fv) else np.nan
    for c in DEMO_COLS:
        # CARD-10 S 级建议：只读 t 之前（严格含观察窗与历史，不含 index 及之后）。
        # Challenge 2019 的 Age/Gender 是静态人口学列，读全序列本不构成泄漏；
        # 收紧到 t 之前 + 断言恒定，消除审稿人疑虑，数值不变。
        past_demo = pd.to_numeric(df[c].iloc[:index], errors="coerce").dropna()
        if len(past_demo):
            assert past_demo.nunique() <= 1, f"{c} 在 t 之前非恒定，不能当静态特征"
            out[c] = float(past_demo.iloc[0])
        else:
            out[c] = np.nan
    return out


def build_dataset_v2(raw_dir: Path = RAW_DIR, out_csv: Path = OUT_CSV,
                     window: int = HORIZON_HOURS, cache_csv: Path | None = None) -> Path:
    """
    生成 v2 正式 CSV。
    - cache_csv 提供时，从已落盘的全特征缓存提取等价列（秒级，用于本次落地；
      两者由同一套 featurize 逻辑产生，结果一致，见 tests）。
    - 否则从 psv 逐例重建（canonical，可独立复现）。
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if cache_csv is not None and Path(cache_csv).exists():
        cache = pd.read_csv(cache_csv)
        missing = (set(V2_FEATURE_NAMES) | {SUBJECT, LABEL}) - set(cache.columns)
        if missing:
            raise ValueError(f"缓存缺少字段：{sorted(missing)}")
        # 校验缓存的 subject 与 label 与主数据集一致
        master = pd.read_csv(ROOT / "data" / "challenge2019" / "processed" / "challenge2019_dataset.csv")
        if len(cache) != len(master) or not np.array_equal(cache[SUBJECT].values, master[SUBJECT].values):
            raise ValueError("缓存与主数据集的 subject 顺序/数量不一致，拒绝使用")
        if not np.array_equal(cache[LABEL].values, master[LABEL].values):
            raise ValueError("缓存标签与主数据集不一致，拒绝使用")
        out = cache[[SUBJECT] + V2_FEATURE_NAMES + [LABEL]].copy()
        out.to_csv(out_csv, index=False)
        print(f"[OK] v2 数据集（缓存提取）落盘：{out_csv}  shape={out.shape}")
        return out_csv

    # canonical：从 psv 重建
    files = sorted((raw_dir / "training_setA").glob("p*.psv")) + \
            sorted((raw_dir / "training_setB").glob("p*.psv"))
    print(f"[INFO] v2 从 psv 重建 {len(files)} 例 ...", flush=True)
    t0 = time.time()
    rows = []
    for i, p in enumerate(files):
        df = _read_psv(p)
        if len(df) < window + 1:
            continue
        idx = _pick_index(df, window)
        if idx is None:
            continue
        r = _featurize_one(df, idx, window)
        r[SUBJECT] = p.parent.name + "__" + p.stem
        # psv 原始列名是 SepsisLabel；落盘时统一改名为项目常量 LABEL（sepsis_label）
        r[LABEL] = int(df.iloc[idx]["SepsisLabel"])
        rows.append(r)
        if (i + 1) % 10000 == 0:
            print(f"  {i+1}/{len(files)}  {time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows)[[SUBJECT] + V2_FEATURE_NAMES + [LABEL]]
    out.to_csv(out_csv, index=False)
    print(f"[OK] v2 数据集（psv 重建）落盘：{out_csv}  shape={out.shape}  {time.time()-t0:.0f}s")
    return out_csv


if __name__ == "__main__":
    # canonical 重建；若想秒级复用缓存，调用 build_dataset_v2(cache_csv=CACHE_CSV)
    build_dataset_v2()
