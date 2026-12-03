"""
Challenge 2019 真实数据模型的端到端核对（需在 MEDGUARD_DATASET=challenge2019 下运行）。

核对：训练好的真实数据模型 → predict 直调 → /predict → /fhir/RiskAssessment
三处概率一致、top_factors 与 FHIR basis 同源、解释开关正常。

用法：
  MEDGUARD_DATASET=challenge2019 .venv/Scripts/python.exe scripts/smoke_challenge2019.py
"""
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

if os.environ.get("MEDGUARD_DATASET", "").strip().lower() != "challenge2019":
    raise SystemExit("必须设 MEDGUARD_DATASET=challenge2019 才跑真实数据端到端核对")

from fastapi.testclient import TestClient

from config import FEATURE_NAMES
from src.api.app import app
from src.models.predict import predict as predict_direct

# 生理合理样本（合成值，非真实患者数据）
FEAT = dict(hr_mean_6h=112, map_mean_6h=66, spo2_mean_6h=93, temp_max_6h=38.9,
            rr_mean_6h=24, lactate_max_6h=3.4, wbc_mean_6h=15.2,
            creatinine_mean_6h=1.6, urine_output_6h=380, age=72, gender=1)


def main() -> None:
    assert set(FEAT) == set(FEATURE_NAMES)

    r = predict_direct(FEAT)
    c = TestClient(app)
    resp = c.post("/predict", json={"patient_id": "CHALLENGE-SMOKE", "features": FEAT})
    fr = c.post("/fhir/RiskAssessment", json={
        "patient_id": "CHALLENGE-SMOKE", "features": FEAT,
        "timestamp": "2026-11-26T21:00:00Z"})

    assert resp.status_code == 200, resp.text
    assert fr.status_code == 200, fr.text
    p_direct = r["sepsis_risk"]
    p_api = resp.json()["sepsis_risk"]
    p_fhir = fr.json()["prediction"][0]["probabilityDecimal"]
    print(f"真实数据模型三处概率: direct={p_direct} /predict={p_api} /fhir={p_fhir}")

    # 概率一致（允许浮点微差）
    assert abs(p_direct - p_api) < 1e-6
    assert abs(p_api - p_fhir) < 1e-6

    top = [x["feature"] for x in resp.json()["top_factors"]]
    basis = [b["identifier"]["value"] for b in fr.json().get("basis", [])]
    print(f"同源核对: /predict top={top} | FHIR basis={basis}")
    assert top == basis, "top_factors 与 FHIR basis 不同源"

    off = c.post("/predict", json={"patient_id": "CHALLENGE-SMOKE",
                                   "features": FEAT, "include_explanation": False})
    assert off.json()["top_factors"] == []
    assert abs(off.json()["sepsis_risk"] - p_api) < 1e-6
    print(f"解释开关: 关闭后 top_factors=[]，概率不变 ✓")

    ra = fr.json()
    print(f"FHIR: resourceType={ra['resourceType']} occurrenceDateTime={ra.get('occurrenceDateTime')} "
          f"has_effectiveDateTime={'effectiveDateTime' in ra}")
    assert "occurrenceDateTime" in ra and "effectiveDateTime" not in ra
    print("全部端到端核对通过 ✓")


if __name__ == "__main__":
    main()
