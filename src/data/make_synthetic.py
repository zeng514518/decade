"""
生成合成 ICU 样本数据，用于在 MIMIC-IV 授权到位前打通全链路。

⚠️ 合成数据只用于"管线联调"，任何指标都没有临床意义，不可写进简历结果。
真实数据到位后，只要保证字段同结构，下游代码一行都不用改。
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import SEED, SYNTH_CSV, FEATURE_NAMES, LABEL, SUBJECT


def make_synthetic(n_patients: int = 400, rows_per_patient: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for pid in range(1, n_patients + 1):
        # 每个患者有一个隐含"易感体质"，使其多次采样相关（模拟患者内聚类）
        frailty = rng.normal(0, 1)
        for _ in range(rows_per_patient):
            hr = np.clip(rng.normal(82 + 10 * frailty, 14), 45, 160)
            map_ = np.clip(rng.normal(78 - 6 * frailty, 12), 40, 120)
            spo2 = np.clip(rng.normal(97 - 1.2 * frailty, 2.0), 85, 100)
            temp = np.clip(rng.normal(37.0 + 0.4 * frailty, 0.7), 35, 41)
            rr = np.clip(rng.normal(17 + 2 * frailty, 4), 8, 40)
            lactate = np.clip(rng.lognormal(mean=-0.4 + 0.25 * frailty, sigma=0.45), 0.4, 12)
            wbc = np.clip(rng.normal(9 + 2.5 * frailty, 3.5), 2, 35)
            creat = np.clip(rng.lognormal(mean=-0.3 + 0.15 * frailty, sigma=0.4), 0.3, 8)
            urine = np.clip(rng.normal(1100 - 250 * frailty, 450), 100, 3000)
            age = int(np.clip(rng.normal(62 + 8 * frailty, 15), 18, 95))
            gender = int(rng.integers(0, 2))

            # 用一个潜在线性打分 + logistic 生成标签，保证特征与标签有真实关联
            score = (
                0.030 * (hr - 80)
                - 0.035 * (map_ - 75)
                - 0.15 * (spo2 - 97)
                + 0.35 * (temp - 37)
                + 0.06 * (rr - 17)
                + 0.55 * (lactate - 1.2)
                + 0.07 * (wbc - 9)
                + 0.30 * (creat - 1.0)
                - 0.0006 * (urine - 1000)
                + 0.010 * (age - 60)
                + 0.9 * frailty
            )
            p = 1 / (1 + np.exp(-(score - 3.0)))
            y = int(rng.random() < p)

            rows.append([pid, hr, map_, spo2, temp, rr, lactate, wbc, creat, urine, age, gender, y])

    df = pd.DataFrame(rows, columns=[SUBJECT] + FEATURE_NAMES + [LABEL])
    return df


if __name__ == "__main__":
    df = make_synthetic()
    df.to_csv(SYNTH_CSV, index=False)
    print(f"[OK] 合成数据已生成：{SYNTH_CSV}")
    print(f"     样本数={len(df)}, 患者数={df[SUBJECT].nunique()}, 阳性率={df[LABEL].mean():.3f}")
    print(df.head(3).to_string(index=False))
