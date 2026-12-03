"""
Claude 严谨线 · 补充测试（CARD-01 交付物 2）
产出日期：2026-11-18

覆盖任务卡要求的最低四类：
  1. 按患者切分无重叠
  2. 特征顺序对齐
  3. FHIR 资源结构合法
  4. API 异常输入返回 422

状态（2026-11-18 念安整合）：
  Claude 初次交付时用 @pytest.mark.xfail(strict=True) 标记了 5 个已知 bug。
  念安已全部修复（见 docs/DECISIONS.md），并移除 xfail 标记——
  这 5 个用例现为正式回归测试，防止 bug 复发。

用法：pytest tests/ -q
"""
import sys
from pathlib import Path

import pytest


def _project_root() -> Path:
    """定位含 config.py 的项目根目录。"""
    here = Path(__file__).resolve().parent
    for root in [here, *here.parents]:
        if (root / "config.py").exists():
            return root
        try:
            children = [c for c in root.iterdir() if c.is_dir()]
        except OSError:
            children = []
        for child in children:
            if (child / "config.py").exists():
                return child
    raise RuntimeError("找不到项目根目录（含 config.py）")


sys.path.insert(0, str(_project_root()))

from config import FEATURE_NAMES, LABEL, SUBJECT, FEATURE_LIST_PATH  # noqa: E402
from src.data.make_synthetic import make_synthetic  # noqa: E402
from src.data.features import split_by_patient, xy  # noqa: E402


# ---------------------------------------------------------------- 1. 患者切分无重叠

def test_split_no_patient_overlap():
    df = make_synthetic(n_patients=50, rows_per_patient=3)
    tr, va, te = split_by_patient(df)

    sub_tr = set(df.iloc[tr][SUBJECT])
    sub_va = set(df.iloc[va][SUBJECT])
    sub_te = set(df.iloc[te][SUBJECT])

    assert sub_tr.isdisjoint(sub_va)
    assert sub_tr.isdisjoint(sub_te)
    assert sub_va.isdisjoint(sub_te)

    all_sub = set(df[SUBJECT])
    assert sub_tr | sub_va | sub_te == all_sub
    assert sub_tr and sub_va and sub_te

    assert len(tr) + len(va) + len(te) == len(df)
    assert len(set(tr) | set(va) | set(te)) == len(df)


# ---------------------------------------------------------------- 2. 特征顺序对齐

def test_feature_order_alignment():
    df = make_synthetic(n_patients=30, rows_per_patient=2)
    X, y = xy(df)
    assert list(X.columns) == FEATURE_NAMES
    assert set(y.unique()) <= {0, 1}

    import json
    on_disk = json.loads(FEATURE_LIST_PATH.read_text(encoding="utf-8"))
    assert on_disk == FEATURE_NAMES


def test_predict_ignores_input_dict_order():
    """推理按 feature_list 顺序重建行，输入 dict 的键序不应影响结果。"""
    from src.models.predict import predict

    ordered = {f: 0.0 for f in FEATURE_NAMES}
    ordered.update(lactate_max_6h=4.0, map_mean_6h=60.0, hr_mean_6h=115.0)
    reversed_dict = dict(reversed(list(ordered.items())))

    a = predict(ordered)
    b = predict(reversed_dict)
    assert a["sepsis_risk"] == b["sepsis_risk"]


# ---------------------------------------------------------------- 3. FHIR 资源结构合法

DISCLAIMER_TEXT = "非医疗器械"


def test_fhir_resource_structure_valid():
    from src.api.fhir import build_risk_assessment

    ra = build_risk_assessment("P001", 0.83)

    assert ra["resourceType"] == "RiskAssessment"
    assert ra["status"] == "final"
    assert ra["subject"]["reference"] == "Patient/P001"
    # CARD-09 B1：R4 RiskAssessment 的评估时刻字段是 occurrence[x]，无 effectiveDateTime
    assert "effectiveDateTime" not in ra
    assert ra["occurrenceDateTime"].endswith("Z")

    pred = ra["prediction"][0]
    assert 0.0 <= pred["probabilityDecimal"] <= 1.0
    qual = pred["qualitativeRisk"]["coding"][0]
    assert qual["code"] in {"negligible", "low", "moderate", "high", "certain"}
    assert pred["whenPeriod"]["start"] < pred["whenPeriod"]["end"]
    assert "outcome" in pred and "rationale" in pred

    assert any(DISCLAIMER_TEXT in n["text"] for n in ra["note"])


# ---------------------------------------------------------------- 4. 回归测试：已修复的 bug

def test_predict_missing_feature_raises():
    """修复 M1：缺失特征必须被拒绝，而不是悄悄填 0.0 产出垃圾概率。"""
    from src.models.predict import predict
    with pytest.raises((ValueError, KeyError)):
        predict({"lactate_max_6h": 4.0, "map_mean_6h": 60.0})


def test_fhir_mitigation_is_top_level_string():
    """修复 B1：mitigation 是 FHIR R4 资源顶层 string，不在 prediction 内。"""
    from src.api.fhir import build_risk_assessment
    ra = build_risk_assessment("P001", 0.83)
    assert "mitigation" not in ra["prediction"][0]
    assert isinstance(ra.get("mitigation"), str)


def test_fhir_snomed_code_correct():
    """修复 B2：SNOMED 'Sepsis (disorder)' 现行码 91302008（仅用于评估类型 code）。"""
    from src.api.fhir import build_risk_assessment
    ra = build_risk_assessment("P001", 0.83)
    assert ra["code"]["coding"][0]["code"] == "91302008"
    # CARD-09 M4：outcome 不再用确诊码描述 physiology-only surrogate
    outcome = ra["prediction"][0]["outcome"]
    assert "coding" not in outcome
    assert "surrogate" in outcome["text"]


def _api_client():
    from fastapi.testclient import TestClient
    from src.api.app import app
    return TestClient(app)


def _valid_features():
    """生理合理的默认样本（注意 temp_max_6h 下限 20、spo2 ≤100）。"""
    f = {name: 1.0 for name in FEATURE_NAMES}
    f.update(hr_mean_6h=80.0, map_mean_6h=90.0, spo2_mean_6h=98.0,
             temp_max_6h=37.0, rr_mean_6h=16.0, age=50.0,
             urine_output_6h=1000.0)
    return f


def test_api_missing_feature_returns_422():
    """修复 M1：缺特征应返回 422。"""
    client = _api_client()
    resp = client.post("/predict", json={"patient_id": "P001",
                                         "features": {"lactate_max_6h": 3.4}})
    assert resp.status_code == 422


def test_api_non_numeric_feature_returns_422():
    """修复 M1：非数值特征应返回 422，不再是 ValueError→500。"""
    client = _api_client()
    features = _valid_features()
    features["hr_mean_6h"] = "not-a-number"
    resp = client.post("/predict", json={"patient_id": "P001", "features": features})
    assert resp.status_code == 422


def test_api_out_of_range_returns_422():
    """修复 M1（额外）：生理上不可能的越界值应返回 422。"""
    client = _api_client()
    features = _valid_features()
    features["spo2_mean_6h"] = 300  # 血氧不可能 300%
    resp = client.post("/predict", json={"patient_id": "P001", "features": features})
    assert resp.status_code == 422


# ---------------------------------------------------------------- W2 C：解释开关
def test_api_explanation_toggle():
    """include_explanation=False 时 /predict 不带 top_factors，概率不变。"""
    client = _api_client()
    base = {"patient_id": "P001", "features": _valid_features()}

    on = client.post("/predict", json={**base, "include_explanation": True}).json()
    off = client.post("/predict", json={**base, "include_explanation": False}).json()

    assert len(on["top_factors"]) == 3
    assert off["top_factors"] == []
    assert on["sepsis_risk"] == off["sepsis_risk"]
    assert on["alert_level"] == off["alert_level"]


def test_api_fhir_toggle_basis():
    """FHIR endpoint 同样遵守解释开关：关解释则 basis 为空，报文仍合法。"""
    client = _api_client()
    base = {"patient_id": "P001", "features": _valid_features()}

    on = client.post("/fhir/RiskAssessment",
                     json={**base, "include_explanation": True}).json()
    off = client.post("/fhir/RiskAssessment",
                      json={**base, "include_explanation": False}).json()

    assert len(on["basis"]) == 3
    assert off["basis"] == []
    # 报文结构依然合法
    for ra in (on, off):
        assert ra["resourceType"] == "RiskAssessment"
        assert 0 <= ra["prediction"][0]["probabilityDecimal"] <= 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
