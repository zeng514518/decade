"""
Challenge 2019 v2（70 特征增强版）端到端闭环核对。

核对：v2 模型 → predict 直调 → /predict → /fhir/RiskAssessment
三处概率一致、top_factors 与 FHIR basis 同源、SHAP 解释开关正常、FHIR R4 字段合法。

用法：
  MEDGUARD_DATASET=challenge2019_v2 .venv/Scripts/python.exe scripts/smoke_challenge2019_v2.py
"""
import os
import sys
import warnings

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

if os.environ.get("MEDGUARD_DATASET", "").strip().lower() != "challenge2019_v2":
    raise SystemExit("必须设 MEDGUARD_DATASET=challenge2019_v2 才跑 v2 端到端核对")

from fastapi.testclient import TestClient

from config import FEATURE_NAMES, V2_SENSOR_COLS
from src.api.app import app
from src.models.predict import predict as predict_direct

# 生理合理的合成值（非真实患者数据），按各列的常见量级给默认值。
_TYPICAL = {
    "HR": 110, "O2Sat": 94, "Temp": 38.5, "SBP": 110, "MAP": 72, "DBP": 65,
    "Resp": 22, "EtCO2": 35, "BaseExcess": -3, "HCO3": 22, "FiO2": 40,
    "pH": 7.38, "PaCO2": 40, "SaO2": 96, "AST": 30, "BUN": 20,
    "Alkalinephos": 80, "Calcium": 9.0, "Chloride": 105, "Creatinine": 1.3,
    "Bilirubin_direct": 0.5, "Glucose": 130, "Lactate": 2.6, "Magnesium": 2.0,
    "Phosphate": 3.5, "Potassium": 4.2, "Bilirubin_total": 0.9, "TroponinI": 0.05,
    "Hct": 36, "Hgb": 12, "PTT": 30, "WBC": 13, "Fibrinogen": 300, "Platelets": 220,
    "Age": 72, "Gender": 1,
}


def build_feature_dict() -> dict:
    feat = {}
    for name in FEATURE_NAMES:
        base = name[:-7] if name.endswith("_winmax") else (name[:-5] if name.endswith("_fill") else name)
        feat[name] = _TYPICAL[base]
    return feat


def main() -> None:
    FEAT = build_feature_dict()
    assert set(FEAT) == set(FEATURE_NAMES) and len(FEAT) == 70
    print(f"v2 特征数={len(FEAT)}（70）")

    r = predict_direct(FEAT)
    c = TestClient(app)
    resp = c.post("/predict", json={"patient_id": "CHALLENGE-V2-SMOKE", "features": FEAT})
    fr = c.post("/fhir/RiskAssessment", json={
        "patient_id": "CHALLENGE-V2-SMOKE", "features": FEAT,
        "timestamp": "2026-11-26T21:00:00Z"})

    assert resp.status_code == 200, resp.text
    assert fr.status_code == 200, fr.text
    p_direct = r["sepsis_risk"]
    p_api = resp.json()["sepsis_risk"]
    p_fhir = fr.json()["prediction"][0]["probabilityDecimal"]
    print(f"v2 模型三处概率: direct={p_direct} /predict={p_api} /fhir={p_fhir}")
    print(f"model_version={r['model_version']}  alert={r['alert_level']}")
    assert "v2.0" in r["model_version"]

    assert abs(p_direct - p_api) < 1e-6
    assert abs(p_api - p_fhir) < 1e-6

    top = [x["feature"] for x in resp.json()["top_factors"]]
    basis = [b["identifier"]["value"] for b in fr.json().get("basis", [])]
    print(f"同源核对: /predict top={top} | FHIR basis={basis}")
    assert top == basis, "top_factors 与 FHIR basis 不同源"

    off = c.post("/predict", json={"patient_id": "CHALLENGE-V2-SMOKE",
                                   "features": FEAT, "include_explanation": False})
    assert off.json()["top_factors"] == []
    assert abs(off.json()["sepsis_risk"] - p_api) < 1e-6
    print("解释开关: 关闭后 top_factors=[]，概率不变 ✓")

    ra = fr.json()
    assert "occurrenceDateTime" in ra and "effectiveDateTime" not in ra
    print(f"FHIR: resourceType={ra['resourceType']} occurrenceDateTime={ra.get('occurrenceDateTime')}")
    print("全部 v2 端到端核对通过 ✓")


if __name__ == "__main__":
    main()
