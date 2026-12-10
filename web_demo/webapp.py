"""
MedGuard-ICU · 纯 HTTP 网页演示后端（外发版）。

设计目标：完全不依赖 WebSocket / Streamlit，只用普通 HTTP，
规避部分发布平台反向代理拦截带 Origin 的 WebSocket 导致 Streamlit 卡骨架屏的问题。

三个 endpoint（全部普通 HTTP）：
  GET  /              -> 单页 HTML（内联 CSS/JS，零外部 CDN）
  GET  /api/config    -> 滑块配置：70 特征的名称/中文/量程/正常区间/默认值
  POST /api/predict   -> 一次拿全：风险分 + SHAP top factors + FHIR RiskAssessment

模型与数字口径与本机 v2 Streamlit 版完全同源：predict / fhir / config 直接复用。
隐私：仅合成样例交互，无任何真实患者数据；FHIR 用合成 ID。
"""
import sys
import math
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from config import (FEATURE_NAMES, DISCLAIMER, DATASET,
                    NORMAL_RANGES_V1, NORMAL_RANGES_V2_BASE)
from src.models.predict import predict, FEATURE_RANGES, MODEL_VERSION, decision_threshold
from src.api.fhir import build_risk_assessment

app = FastAPI(title="MedGuard-ICU Web Demo", version=MODEL_VERSION)

# ---- 34 个基础生理列的中文名（v2 的 winmax/fill 共用；Age/Gender 单列）----
ZH_BASE = {
    "HR": "心率", "O2Sat": "血氧饱和度", "Temp": "体温", "SBP": "收缩压",
    "MAP": "平均动脉压", "DBP": "舒张压", "Resp": "呼吸频率", "EtCO2": "呼气末CO2",
    "BaseExcess": "碱剩余", "HCO3": "碳酸氢根", "FiO2": "吸入氧浓度", "pH": "动脉血pH",
    "PaCO2": "动脉二氧化碳分压", "SaO2": "动脉血氧饱和度", "AST": "谷草转氨酶",
    "BUN": "尿素氮", "Alkalinephos": "碱性磷酸酶", "Calcium": "血钙",
    "Chloride": "血氯", "Creatinine": "肌酐", "Bilirubin_direct": "直接胆红素",
    "Glucose": "血糖", "Lactate": "乳酸", "Magnesium": "血镁", "Phosphate": "血磷",
    "Potassium": "血钾", "Bilirubin_total": "总胆红素", "TroponinI": "肌钙蛋白I",
    "Hct": "红细胞压积", "Hgb": "血红蛋白", "PTT": "凝血酶原时间",
    "WBC": "白细胞", "Fibrinogen": "纤维蛋白原", "Platelets": "血小板",
    "Age": "年龄", "Gender": "性别",
}
SUFFIX_ZH = {"_winmax": "·6h峰值", "_fill": "·历史回填"}


def _base_of(name: str) -> str:
    if name.endswith("_winmax"):
        return name[:-7]
    if name.endswith("_fill"):
        return name[:-5]
    return name


def _zh_label(name: str) -> str:
    base = _base_of(name)
    zh = ZH_BASE.get(base, base)
    if name.endswith("_winmax"):
        return f"{zh} {SUFFIX_ZH['_winmax']}"
    if name.endswith("_fill"):
        return f"{zh} {SUFFIX_ZH['_fill']}"
    return zh


def _normal_of(name: str):
    """返回 (lo, hi, unit) 或 None；Age/Gender 无正常区间。"""
    if DATASET == "challenge2019_v2":
        return NORMAL_RANGES_V2_BASE.get(_base_of(name))
    return NORMAL_RANGES_V1.get(name)


def _default_of(name: str, lo: float, hi: float) -> float:
    """默认值取正常区间中点，贴近正常人；无区间取量程中点。与 Streamlit 一致。"""
    if name in ("Gender", "gender"):
        return 1.0
    if name in ("Age", "age"):
        return 65.0
    rng = _normal_of(name)
    mid = (rng[0] + rng[1]) / 2 if rng else (lo + hi) / 2
    return max(lo, min(hi, mid))


@app.get("/", response_class=HTMLResponse)
def index():
    html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION, "dataset": DATASET,
            "n_features": len(FEATURE_NAMES)}


@app.get("/api/config")
def config_api():
    features = []
    for name in FEATURE_NAMES:
        lo, hi = FEATURE_RANGES[name]
        rng = _normal_of(name)
        features.append({
            "name": name,
            "label": _zh_label(name),
            "lo": float(lo), "hi": float(hi),
            "is_category": name in ("Gender", "gender"),
            "is_age": name in ("Age", "age"),
            "normal": ({"lo": rng[0], "hi": rng[1], "unit": rng[2]} if rng else None),
            "default": _default_of(name, float(lo), float(hi)),
        })
    # 仅调整展示顺序：先全部 6h 峰值(winmax)，再全部历史回填(fill)，最后 Age/Gender。
    # 模型 FEATURE_NAMES 顺序不动；前端 collect() 按 name 收字典、predict 内部按
    # FEATURE_NAMES 对齐，展示重排不影响预测/SHAP/FHIR 的任何数字口径。
    features = (
        [f for f in features if f["name"].endswith("_winmax")]
        + [f for f in features if f["name"].endswith("_fill")]
        + [f for f in features if not (f["name"].endswith("_winmax") or f["name"].endswith("_fill"))]
    )
    return {
        "model_version": MODEL_VERSION,
        "dataset": DATASET,
        "disclaimer": DISCLAIMER,
        "threshold": decision_threshold(),
        "features": features,
    }


class PredictIn(BaseModel):
    patient_id: str = "DEMO-P001"
    features: dict


@app.post("/api/predict")
def predict_api(req: PredictIn):
    raw = req.features
    # 组装完整 70 特征；缺失或非有限值按"未测"→NaN（v2 契约，LightGBM 原生处理）
    feats = {}
    for name in FEATURE_NAMES:
        v = raw.get(name)
        if v is None:
            feats[name] = float("nan")
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail=f"{name} 不是数值")
        if not math.isfinite(fv):
            raise HTTPException(status_code=422, detail=f"{name} 必须是有限数值")
        feats[name] = fv

    result = predict(feats, with_explanation=True)
    fhir = build_risk_assessment(
        req.patient_id, result["sepsis_risk"],
        top_factors=result.get("top_factors"),
        threshold=result["decision_threshold"],
    )
    return {
        "patient_id": req.patient_id,
        "sepsis_risk": result["sepsis_risk"],
        "alert_level": result["alert_level"],
        "decision_threshold": result["decision_threshold"],
        "model_version": result["model_version"],
        "top_factors": result.get("top_factors", []),
        "fhir": fhir,
    }
