"""
FastAPI 接口层：4 个 endpoint。

启动：uvicorn src.api.app:app --reload
文档：http://127.0.0.1:8000/docs （FastAPI 自动生成，可直接交互测试）

遵循 Claude 评审 M1：features 用强类型 Pydantic 模型，缺失/非数值/越界自动返回 422。
"""
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, field_validator, create_model
import math

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import FEATURE_NAMES, DISCLAIMER, DATASET
from src.models.predict import predict, MODEL_VERSION, decision_threshold, FEATURE_RANGES
from src.api.fhir import build_risk_assessment

app = FastAPI(title="MedGuard-ICU 脓毒症预警 API", version=MODEL_VERSION,
              description=f"研究原型。{DISCLAIMER}")


def _sanitize_nonfinite(obj):
    """递归把非有限 float 转成字符串，避免 422 响应序列化时抛 ValueError。

    FastAPI 默认 request_validation_exception_handler 用 jsonable_encoder(exc.errors())
    后交给 JSONResponse；jsonable_encoder 原样保留 inf/nan，JSONResponse 内部
    json.dumps(allow_nan=False) 抛 ValueError → 服务端异常而非干净 422（S-C13）。
    错误对象里非有限值只可能出现在 input 字段（含嵌套 dict/list），此处递归兜住。
    """
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)  # "inf" / "-inf" / "nan"
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nonfinite(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def _clean_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """S-C13：422 错误对象含 inf/nan 时仍返回干净 422，形状与 FastAPI 默认一致。"""
    detail = _sanitize_nonfinite(jsonable_encoder(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": detail})


class _FeaturesBase(BaseModel):
    """修复 S2：Pydantic float 默认放行 NaN/Inf，显式拒绝，返回 422。"""

    @field_validator("*")
    @classmethod
    def _reject_nonfinite(cls, v):
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("特征必须是有限数值（NaN/Inf 不接受）")
        return v


def _build_features_model():
    """按当前数据集的 FEATURE_NAMES 动态生成字段模型。

    v1=11 字段、v2=70 字段，范围来自 predict.FEATURE_RANGES。
    - v1（合成）：所有字段必填，NaN/Inf 拒绝（S2 契约不变）。
    - v2（真实）：字段可选——未传/传 null 表示"该化验未测"，映射为 NaN 交给
      LightGBM 原生处理（与训练一致，CARD-10 M-C12 修复）；Inf 仍拒、越界仍 422。
      这是"未测≠违法"的正确契约：真实患者任一化验未测不该被服务挡在门外。
    """
    allow_missing = DATASET == "challenge2019_v2"
    fields = {}
    for name in FEATURE_NAMES:
        lo, hi = FEATURE_RANGES[name]
        ftype = int if name in ("gender", "Gender") else float
        if allow_missing:
            # None = 未测；非 None 时仍做范围校验与有限值校验。
            fields[name] = (Optional[ftype], Field(
                default=None, ge=lo, le=hi,
                description=f"{name} [{lo},{hi}]；null=未测"))
        else:
            fields[name] = (ftype, Field(
                ..., ge=lo, le=hi, description=f"{name} [{lo},{hi}]"))
    return create_model("Features", __base__=_FeaturesBase, **fields)


Features = _build_features_model()
"""修复 M1：生理范围校验 + 非数值拒绝；v2 额外允许 null=未测（M-C12）。"""


class PredictRequest(BaseModel):
    patient_id: str = Field(..., json_schema_extra={"example": "P00123"})
    timestamp: Optional[str] = None
    features: Features
    # W2 C：解释开关。压测/批处理时可关掉 SHAP 只出概率；默认开（作品集演示需要解释）。
    include_explanation: bool = True


class TopFactor(BaseModel):
    """SHAP 解释的一个因子；feature 名与 FHIR basis.display 同源。"""
    feature: str
    shap_value: float
    direction: str
    label_zh: str


class PredictResponse(BaseModel):
    patient_id: str
    sepsis_risk: float
    alert_level: str
    decision_threshold: float
    model_version: str
    top_factors: list[TopFactor] = Field(default_factory=list)


def _features_to_dict(features: Features) -> dict:
    """v2：null=未测 → NaN，与训练时 LightGBM 原生吃 missing 的契约一致（M-C12）。"""
    d = features.model_dump()
    return {k: (float("nan") if v is None else v) for k, v in d.items()}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "model_version": MODEL_VERSION,
            "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/model/info")
def model_info():
    # 【顺延第 17 项 · 2026-12-01 端到端实跑修复】task 需随数据集切换：
    # 阶段 0 合成版写死 "synthetic demo"，切到 Challenge 2019 真实数据后仍返回该串，
    # 会让调用者误以为在用合成数据。physiology-only（不含感染信号）三档成立、保留。
    task_desc = {
        "synthetic": "Sepsis-associated acute deterioration risk within 6h (synthetic demo, physiology-only)",
        "challenge2019": "Sepsis-associated acute deterioration risk within 6h (PhysioNet/CinC Challenge 2019 real data, physiology-only)",
        "challenge2019_v2": "Sepsis-associated acute deterioration risk within 6h (PhysioNet/CinC Challenge 2019 real data, v2 enhanced features, physiology-only)",
    }
    return {"type": "LightGBM", "version": MODEL_VERSION,
            "features": FEATURE_NAMES, "feature_ranges": FEATURE_RANGES,
            "task": task_desc[DATASET]}


@app.post("/predict", response_model=PredictResponse)
def do_predict(req: PredictRequest):
    result = predict(_features_to_dict(req.features),
                     with_explanation=req.include_explanation)
    return {"patient_id": req.patient_id, **result}


@app.post("/fhir/RiskAssessment")
def fhir_risk_assessment(req: PredictRequest):
    result = predict(_features_to_dict(req.features),
                     with_explanation=req.include_explanation)
    ts = None
    if req.timestamp:
        try:
            ts = datetime.fromisoformat(req.timestamp.replace("Z", "+00:00"))
        except ValueError:
            ts = None
    return build_risk_assessment(req.patient_id, result["sepsis_risk"], ts,
                                 top_factors=result.get("top_factors"),
                                 threshold=result["decision_threshold"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
