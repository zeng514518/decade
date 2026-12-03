"""
导出独立 FHIR R4 样例文件 `reports/fhir_sample.json`。

用途：投递与讲述时可直接打开一份真实模型跑出来的标准资源，不用翻文档。
输入：生理合理的**合成示例值**（非真实患者，复用 smoke_challenge2019_v2 的 _TYPICAL）。
模型：v2.0-challenge2019（70 特征）；解释：SHAP Top 3 同步写入 basis。

用法：
  .venv/Scripts/python.exe scripts/export_fhir_sample.py
  （脚本内默认切到 challenge2019_v2；若外部已设其他数据集会拒绝运行，防止串版本。）
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# 必须在 import config 之前锁定数据集，否则样例会串到合成版模型。
os.environ.setdefault("MEDGUARD_DATASET", "challenge2019_v2")

from fastapi.testclient import TestClient

from config import FEATURE_NAMES
from src.api.app import app

# 生理合理的合成值，非任何真实患者记录。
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
        base = (name[:-7] if name.endswith("_winmax")
                else name[:-5] if name.endswith("_fill") else name)
        feat[name] = _TYPICAL[base]
    return feat


def main() -> None:
    if os.environ["MEDGUARD_DATASET"].strip().lower() != "challenge2019_v2":
        raise SystemExit("样例必须由 v2 模型生成，勿用合成版/其他数据集覆盖")
    feat = build_feature_dict()
    assert set(feat) == set(FEATURE_NAMES) and len(feat) == 70

    client = TestClient(app)
    resp = client.post("/fhir/RiskAssessment", json={
        "patient_id": "DEMO-P001",              # 明确标注为演示用合成 ID，非真实患者
        "timestamp": "2026-11-28T21:00:00Z",    # 固定时刻，保证样例可复现
        "features": feat,
    })
    resp.raise_for_status()
    ra = resp.json()

    out = ROOT / "reports" / "fhir_sample.json"
    out.write_text(json.dumps(ra, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pred = ra["prediction"][0]
    print(f"已导出：{out}")
    print(f"resourceType={ra['resourceType']} id={ra['id']} status={ra['status']}")
    print(f"occurrenceDateTime={ra['occurrenceDateTime']}")
    print(f"model={ra['method']['text']}")
    print(f"risk={pred['probabilityDecimal']}  basis={len(ra['basis'])} 项")
    assert "occurrenceDateTime" in ra and "effectiveDateTime" not in ra
    assert len(ra["basis"]) == 3 and pred["probabilityDecimal"] > 0


if __name__ == "__main__":
    main()
