"""
推理封装：进程内单例加载模型，供 API 与 Streamlit 共用。

关键纪律：推理时必须按 feature_list.json 的顺序重排输入列。
列顺序错位是最隐蔽的线上 bug —— LightGBM 不报错，但预测全错。

遵循 Claude 评审的 M1（拒绝缺失/非法特征）、M2（告警分级锚定决策阈值）修复。
"""
import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import lightgbm as lgb

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (MODEL_PATH, FEATURE_LIST_PATH, THRESHOLD_PATH,
                    DEFAULT_THRESHOLD, FEATURE_NAMES, DATASET)

MODEL_VERSION = ("v2.0-challenge2019" if DATASET == "challenge2019_v2"
                 else "v1.0-challenge2019" if DATASET == "challenge2019"
                 else "v1.0-synthetic")

# 生理合理范围（供 API 层 Pydantic 校验用；修复 M1）。
# 范围刻意宽松，只拦截"生理上不可能"的值（如负心率、血氧 300），不误伤真实极值。
_V1_RANGES = {
    "hr_mean_6h": (0, 300),
    "map_mean_6h": (0, 250),
    "spo2_mean_6h": (0, 100),
    "temp_max_6h": (20, 45),
    "rr_mean_6h": (0, 80),
    "lactate_max_6h": (0, 40),
    "wbc_mean_6h": (0, 100),
    "creatinine_mean_6h": (0, 30),
    "urine_output_6h": (0, 5000),
    "age": (0, 120),
    "gender": (0, 1),
}

# v2 特征（Challenge 2019 的 34 生理列 × {winmax, fill} + Age/Gender）的范围。
# 刻意宽松，只拦"生理上不可能"的值；按列名前缀统一给范围，个别列特例覆盖。
_V2_PREFIX_RANGES = {
    "HR": (0, 300), "O2Sat": (0, 100), "SaO2": (0, 100), "Temp": (20, 45),
    "SBP": (0, 300), "MAP": (0, 250), "DBP": (0, 200), "Resp": (0, 80),
    "EtCO2": (0, 100), "BaseExcess": (-30, 30), "HCO3": (0, 60),
    "FiO2": (0, 100), "pH": (6.5, 8.0), "PaCO2": (0, 100),
    "AST": (0, 5000), "BUN": (0, 200), "Alkalinephos": (0, 5000),
    "Calcium": (0, 20), "Chloride": (0, 200), "Creatinine": (0, 30),
    "Bilirubin_direct": (0, 100), "Bilirubin_total": (0, 100),
    "Glucose": (0, 2000), "Lactate": (0, 40), "Magnesium": (0, 20),
    "Phosphate": (0, 20), "Potassium": (0, 20), "TroponinI": (0, 100),
    "Hct": (0, 100), "Hgb": (0, 30), "PTT": (0, 300), "WBC": (0, 100),
    "Fibrinogen": (0, 2000), "Platelets": (0, 2000),
    "Age": (0, 120), "Gender": (0, 1),
}


def _v2_range(name: str) -> tuple[float, float]:
    """v2 特征名 XXX_winmax / XXX_fill → 按基础列名取范围；找不到给 Permissive 兜底。"""
    base = name[:-7] if name.endswith("_winmax") else (name[:-5] if name.endswith("_fill") else name)
    return _V2_PREFIX_RANGES.get(base, (0, 1e6))


FEATURE_RANGES = (_V1_RANGES if DATASET != "challenge2019_v2"
                  else {f: _v2_range(f) for f in FEATURE_NAMES})


@lru_cache(maxsize=1)
def _load():
    """单例加载：整个进程只读一次磁盘。"""
    # LightGBM 的 C 层在 Windows 下不支持中文路径读写。先复制到 ASCII 临时路径再加载。
    with tempfile.TemporaryDirectory() as _tmp:
        tmp_model = Path(_tmp) / "model.txt"
        shutil.copyfile(MODEL_PATH, tmp_model)
        model = lgb.Booster(model_file=str(tmp_model))
    features = json.loads(FEATURE_LIST_PATH.read_text(encoding="utf-8"))
    thr = DEFAULT_THRESHOLD
    if THRESHOLD_PATH.exists():
        thr = float(json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"])
    return model, features, thr


def decision_threshold() -> float:
    """当前决策阈值（验证集反推，未启动时回退默认值）。"""
    return _load()[2]


def risk_level(p: float, threshold: float | None = None) -> str:
    """修复 M2：告警分级锚定决策阈值，不再用固定 0.3/0.6。

    分级语义：
      low      p <  thr         未达干预阈值
      medium   thr <= p < 2*thr 达阈值，需关注
      high     p >= 2*thr       远高于阈值，强预警
    这样 UI 的"告警等级"与"是否超阈值"永远一致，不会自相矛盾。
    """
    thr = threshold if threshold is not None else decision_threshold()
    if p >= 2 * thr:
        return "high"
    if p >= thr:
        return "medium"
    return "low"


def predict(features: dict, with_explanation: bool = True) -> dict:
    """
    输入：特征字典，键为 FEATURE_NAMES 中的名字（全部必填、必须为数值）。
    输出：风险概率、告警等级、阈值、模型版本，以及 SHAP Top 因子（默认带）。

    修复 M1：缺失特征或非数值 → 抛 ValueError，绝不静默填 0.0。
    这样 API 层可转成 422，而不是用垃圾输入产出看似正常的概率。

    with_explanation=True 时附带 top_factors——"解释—依据—接口"同源：
    FHIR basis 直接引用这里的 feature 名。TreeExplainer 单样本毫秒级，不拖慢 API。
    """
    model, feat_order, thr = _load()

    missing = [f for f in feat_order if f not in features]
    if missing:
        raise ValueError(f"缺失特征：{missing}")

    row_values = []
    for f in feat_order:
        v = features[f]
        if v is None or isinstance(v, bool):
            raise ValueError(f"特征 {f} 必须是数值，收到 {v!r}")
        try:
            row_values.append(float(v))
        except (TypeError, ValueError):
            raise ValueError(f"特征 {f} 必须是数值，收到 {v!r}")

    row = np.array([row_values])
    prob = float(model.predict(row)[0])
    result = {
        "sepsis_risk": round(prob, 4),
        "alert_level": risk_level(prob, thr),
        "decision_threshold": round(thr, 4),
        "model_version": MODEL_VERSION,
    }
    if with_explanation:
        # 延迟导入，避免 explain ↔ predict 循环导入
        from src.models.explain import top_factors
        result["top_factors"] = top_factors(features)
    return result


if __name__ == "__main__":
    # CARD-10 S-C12a：demo 从 FEATURE_NAMES/FEATURE_RANGES 动态生成，
    # v1（11 字段）与 v2（70 字段）都能直接 python -m src.models.predict 跑通。
    demo = {}
    for _f in FEATURE_NAMES:
        _lo, _hi = FEATURE_RANGES[_f]
        demo[_f] = 1 if _f in ("gender", "Gender") else max(_lo, min(_hi, (_lo + _hi) / 2))
    print(predict(demo))
