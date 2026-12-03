"""
PhysioNet/CinC Challenge 2019 真实数据加载器。

把公开训练集 A/B（每 subject 一个逐小时 psv，41 列）转成项目统一的
(subject_id, *FEATURE_NAMES, sepsis_label) 单行结构，供现有 train/evaluate 管线直接消费。

设计要点（全部有据可查，见 docs/LOAD_CHALLENGE2019_NOTES.md）：
1. 标签口径：官方 SepsisLabel=1 当 t >= t_sepsis-6（标签前移 6h）。我们取每个 subject
   的"预警时刻"= 首次 label=1 的时刻前 6h（即 t_sepsis-12？不——见下）。
   实际上：官方已把 onset 前移 6h 标到 SepsisLabel，所以我们直接用逐小时 label：
   在 subject 的小时序列里，取"index 时刻"= 该 subject 首次 label 从 0→1 的时刻，
   观察窗 [index-6h, index)，预测窗 = index 时刻的 label。这样观察窗全在 label=0 区
   （无泄漏），预测的是"6h 后是否进入 label=1 段"= 严格对齐本项目 horizon=6h。
2. 观察窗聚合：11 个同名特征中，6h 窗口类的按 past 6 行聚合（mean/max）；
   age/gender 取常量；urine_output_6h 在 Challenge 2019 中**不存在**，显式置 NaN
   （不静默填 0），LightGBM 原生支持缺失值。
3. 无 sepsis 的 subject：label 全程 0，取其中点时刻为 index，同样取 past 6h 观察窗。
4. 切分：复用 features.split_by_patient，按 subject_id 分组，无重叠。
5. 忠实警告：这是"本地患者级切分评估"，不是官方隐藏测试集榜单成绩。

隐私：本模块处理真实患者数据，只读本地 psv，不向任何外部服务发送。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import FEATURE_NAMES, LABEL, SUBJECT, HORIZON_HOURS

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "challenge2019" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "challenge2019" / "processed"
OUT_CSV = PROCESSED_DIR / "challenge2019_dataset.csv"

# 官方 41 列（40 特征 + SepsisLabel）。逐小时一行。
COLS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets", "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS",
    "SepsisLabel",
]

# 项目 11 特征 → Challenge 2019 的列 + 聚合方式。
# urine_output_6h 官方无对应列 → 显式 NaN（见模块 docstring）。
FEATURE_MAP = {
    "hr_mean_6h": ("HR", "mean"),
    "map_mean_6h": ("MAP", "mean"),
    "spo2_mean_6h": ("O2Sat", "mean"),
    "temp_max_6h": ("Temp", "max"),
    "rr_mean_6h": ("Resp", "mean"),
    "lactate_max_6h": ("Lactate", "max"),
    "wbc_mean_6h": ("WBC", "mean"),
    "creatinine_mean_6h": ("Creatinine", "mean"),
    "urine_output_6h": (None, None),   # 官方无尿量列
    "age": ("Age", "last"),
    "gender": ("Gender", "last"),
}

# 年龄脱敏：官方 ≥90 记为 100，保留原样并在文档说明（不伪装成真实年龄）。


def _read_psv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    if list(df.columns) != COLS:
        raise ValueError(f"{path.name} 列结构不符：{list(df.columns)[:3]}...")
    return df


def _aggregate_window(df: pd.DataFrame, index: int, window: int) -> dict:
    """取 [index-window, index) 的观察窗，按 FEATURE_MAP 聚合。"""
    lo = max(0, index - window)
    win = df.iloc[lo:index]
    out = {}
    for feat, (col, how) in FEATURE_MAP.items():
        if col is None:
            out[feat] = np.nan
            continue
        vals = pd.to_numeric(win[col], errors="coerce").dropna()
        if vals.empty:
            out[feat] = np.nan
        elif how == "mean":
            out[feat] = float(vals.mean())
        elif how == "max":
            out[feat] = float(vals.max())
        elif how == "last":
            # age/gender 是 subject 级常量：取整个序列首个非空值，
            # 比只看 index 行稳（index 行可能恰好缺失）。
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            out[feat] = float(series.iloc[0]) if len(series) else np.nan
        else:
            raise ValueError(f"未知聚合方式 {how}")
    return out


def _pick_index(df: pd.DataFrame, window: int) -> int | None:
    """
    选预警时刻 index（0-based 行号），满足 index>=window（有完整观察窗）。
    - 阳性：首次 label=1 的行。官方该行即 t_sepsis-6；观察窗 [index-6,index)
      全在 label=0 段，预测该行 label=1 → 提前 6h 预警，无泄漏。
    - 阴性：取序列中点（有完整窗即可）。
    """
    labels = df["SepsisLabel"].values
    ones = np.where(labels == 1)[0]
    if len(ones):
        first1 = int(ones[0])
        idx = max(first1, window)
        # 若 first1 < window（onset 太早，观察窗不足），跳过该 subject
        if first1 < window:
            return None
        return idx
    # 全阴：取中点，保证有完整观察窗
    idx = len(df) // 2
    if idx < window:
        return None
    return idx


def process_one(path: Path, window: int = HORIZON_HOURS) -> dict | None:
    df = _read_psv(path)
    if len(df) < window + 1:
        return None
    idx = _pick_index(df, window)
    if idx is None:
        return None
    row = _aggregate_window(df, idx, window)
    row[SUBJECT] = path.parent.name + "__" + path.stem  # A/B 集前缀避免重名
    row[LABEL] = int(df.iloc[idx]["SepsisLabel"])
    return row


def build_dataset(raw_dir: Path = RAW_DIR, out_csv: Path = OUT_CSV,
                  window: int = HORIZON_HOURS, limit: int | None = None) -> Path:
    """遍历 A/B 集所有 psv，生成统一 CSV。limit 仅用于调试小样本。"""
    sub_dirs = [raw_dir / "training_setA", raw_dir / "training_setB"]
    rows = []
    n_total = 0
    n_skip = 0
    for sd in sub_dirs:
        if not sd.exists():
            raise FileNotFoundError(f"数据目录不存在：{sd}（先跑 scripts/download_challenge2019.py）")
        files = sorted(sd.glob("p*.psv"))
        if limit:
            files = files[:limit]
        for p in files:
            n_total += 1
            try:
                r = process_one(p, window)
            except Exception as e:  # noqa: BLE001
                n_skip += 1
                if n_skip <= 5:
                    print(f"[WARN] 跳过 {p.name}: {type(e).__name__}: {e}")
                continue
            if r is None:
                n_skip += 1
                continue
            rows.append(r)
        print(f"[OK] {sd.name}: 处理 {len(files)} 个文件，累计 {len(rows)} 行", flush=True)

    out_df = pd.DataFrame(rows)
    # 确保列顺序与合成版一致：[subject_id, *FEATURE_NAMES, sepsis_label]
    out_df = out_df[[SUBJECT] + FEATURE_NAMES + [LABEL]]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    prev = float(out_df[LABEL].mean())
    print(f"[OK] 数据集已落盘：{out_csv}")
    print(f"  总文件 {n_total}，跳过 {n_skip}，有效 {len(out_df)} 行，阳性率 {prev:.4f}")
    print(f"  缺失列检查：urine_output_6h 全 NaN = {out_df['urine_output_6h'].isna().all()}（官方无此列，诚实标注）")
    return out_csv


if __name__ == "__main__":
    build_dataset()
