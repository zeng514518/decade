"""
SHAP 可解释性测试：验证"解释—依据—接口"三者一致。

覆盖：
  1. top_factors 结构（feature/shap_value/direction/label_zh）与排序
  2. SHAP 加性一致性：base + sum(SHAP) == 模型 raw_score（数学正确性）
  3. 缺失特征仍被拒绝（与 predict 的 M1 修复一致）
  4. predict 默认带解释、可关闭
  5. FHIR basis / rationale 与 top_factors 同源
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*LightGBM binary classifier.*")

from config import FEATURE_NAMES  # noqa: E402
from src.models.predict import predict, _load, decision_threshold  # noqa: E402
from src.models.explain import (top_factors, _explainer, _ordered_row,
                                _positive_class_values, explain_prediction,
                                counterfactual_hint)  # noqa: E402
from src.api.fhir import build_risk_assessment  # noqa: E402


@pytest.fixture
def sample():
    f = {k: 1.0 for k in FEATURE_NAMES}
    f.update(hr_mean_6h=125.0, map_mean_6h=55.0, spo2_mean_6h=91.0,
             lactate_max_6h=5.0, wbc_mean_6h=16.0, age=74.0, gender=1)
    return f


def test_top_factors_structure_and_ranking(sample):
    tf = top_factors(sample, n=3)
    assert len(tf) == 3
    for item in tf:
        assert set(item) == {"feature", "shap_value", "direction", "label_zh"}
        assert item["feature"] in FEATURE_NAMES
        assert item["direction"] in {"increase_risk", "decrease_risk"}
        assert isinstance(item["shap_value"], float)
    # 按 |SHAP| 降序
    assert abs(tf[0]["shap_value"]) >= abs(tf[1]["shap_value"]) >= abs(tf[2]["shap_value"])


def test_top_factors_direction_matches_sign(sample):
    tf = top_factors(sample)
    for item in tf:
        expect = "increase_risk" if item["shap_value"] > 0 else "decrease_risk"
        assert item["direction"] == expect


def test_shap_additivity(sample):
    """数学正确性：base log-odds + ΣSHAP == 模型 raw_score。"""
    model, _, _ = _load()
    row, _ = _ordered_row(sample)
    values = _positive_class_values(_explainer().shap_values(row))[0]
    base = float(_explainer().expected_value)
    raw_score = model.predict(row, raw_score=True)[0]
    assert abs(base + values.sum() - raw_score) < 0.01


def test_top_factors_rejects_missing():
    with pytest.raises(ValueError, match="缺失特征"):
        top_factors({"lactate_max_6h": 4.0})


def test_predict_explanation_toggle(sample):
    with_exp = predict(sample, with_explanation=True)
    without = predict(sample, with_explanation=False)
    assert "top_factors" in with_exp and len(with_exp["top_factors"]) == 3
    assert "top_factors" not in without
    # 风险概率不受解释开关影响
    assert with_exp["sepsis_risk"] == without["sepsis_risk"]


def test_fhir_basis_matches_explanation(sample):
    """核心亮点：FHIR basis 引用的特征 == SHAP top 特征。"""
    result = predict(sample)
    ra = build_risk_assessment(
        "P001", result["sepsis_risk"],
        top_factors=result["top_factors"],
        threshold=result["decision_threshold"],
    )
    # W2 B：basis 升级为 FHIR R4 Reference，特征名在 identifier.value 里
    basis_features = [b["identifier"]["value"] for b in ra["basis"]]
    shap_features = [f["feature"] for f in result["top_factors"][:3]]
    assert basis_features == shap_features
    # display 带中文名 + SHAP 值，不再是裸 feature 名
    for b, f in zip(ra["basis"], result["top_factors"][:3]):
        assert f["feature"] in b["display"]
        assert "SHAP" in b["display"]
        assert f"{f['shap_value']:+.4f}" in b["display"]
    # rationale 里也引用了同样的特征名，且带 SHAP 数值
    rationale = ra["prediction"][0]["rationale"]
    for name in shap_features:
        assert name in rationale
    assert "SHAP" in rationale


# ---------------------------------------------------------------- W2 A：结构化解释 + 反事实
def test_explain_prediction_structure_and_additivity(sample):
    """结构化出口：11 项贡献、加性校验通过、概率与 predict 一致。"""
    e = explain_prediction(sample)
    assert set(e) == {"base_value", "raw_score", "probability", "contributions",
                      "additivity_check", "top_factors"}
    assert len(e["contributions"]) == 11
    assert e["additivity_check"]["passed"] is True
    assert e["additivity_check"]["max_error"] < 0.01
    assert e["probability"] == predict(sample, with_explanation=False)["sepsis_risk"]


def test_explain_prediction_top_matches_contributions(sample):
    """top_factors 必须是 contributions 的前 3 个，且与 top_factors() 同源。"""
    e = explain_prediction(sample, n_top=3)
    assert e["top_factors"] == e["contributions"][:3]
    standalone = top_factors(sample, n=3)
    assert [c["feature"] for c in e["top_factors"]] == [t["feature"] for t in standalone]


def test_explain_prediction_rejects_missing():
    with pytest.raises(ValueError, match="缺失特征"):
        explain_prediction({"age": 60})


@pytest.fixture
def borderline():
    """略高于决策阈值的临界样本（prob≈0.155），乳酸是主要推手。"""
    f = dict(hr_mean_6h=160.0, map_mean_6h=95.0, spo2_mean_6h=99.0,
             temp_max_6h=37.0, rr_mean_6h=16.0, lactate_max_6h=2.0,
             wbc_mean_6h=14.0, creatinine_mean_6h=0.9,
             urine_output_6h=1200.0, age=45.0, gender=0)
    assert predict(f, with_explanation=False)["sepsis_risk"] > decision_threshold()
    return f


def test_counterfactual_crosses_threshold(borderline):
    """临界样本：把主要推手降到端点，概率确实跨到阈值下方。"""
    hint = counterfactual_hint(borderline, "lactate_max_6h")
    assert hint["crossed"] is True
    assert hint["direction"] == "decrease"
    assert hint["needed_value"] is not None
    assert hint["needed_value"] < hint["current"]
    assert hint["delta"] < 0
    # 按提示改特征，概率确实降到阈值以下
    changed = dict(borderline)
    changed["lactate_max_6h"] = hint["needed_value"]
    assert predict(changed, with_explanation=False)["sepsis_risk"] < decision_threshold()


def test_counterfactual_reports_boundary_when_stuck(sample):
    """高风险样本单特征推不动：诚实返回 crossed=False + 边界概率。"""
    hint = counterfactual_hint(sample, "lactate_max_6h")
    assert 0 <= hint["boundary_probability"] <= 1
    if not hint["crossed"]:
        assert hint["needed_value"] is None
    else:
        assert hint["needed_value"] is not None


# ---------------------------------------------------------------- W2 B：FHIR R4 结构自检
def test_fhir_r4_structure_selfcheck(sample):
    """FHIR R4 RiskAssessment 的硬性结构约束，逐条自检。"""
    result = predict(sample)
    ra = build_risk_assessment("P001", result["sepsis_risk"],
                               top_factors=result["top_factors"],
                               threshold=result["decision_threshold"])
    # 资源类型与状态
    assert ra["resourceType"] == "RiskAssessment"
    assert ra["status"] == "final"
    # SNOMED 编码全局统一
    assert ra["code"]["coding"][0]["code"] == "91302008"
    assert ra["code"]["coding"][0]["system"] == "http://snomed.info/sct"
    # CARD-09 B1：occurrence[x] 而非 effectiveDateTime
    assert "effectiveDateTime" not in ra
    assert "occurrenceDateTime" in ra
    # subject 与患者 ID
    assert ra["subject"]["reference"].startswith("Patient/")
    # probabilityDecimal 在 [0,1]
    pred = ra["prediction"][0]
    assert 0 <= pred["probabilityDecimal"] <= 1
    # whenPeriod 时间窗：end 晚于 start，且都是 ISO 带时区
    start, end = pred["whenPeriod"]["start"], pred["whenPeriod"]["end"]
    assert start.endswith("Z") and end.endswith("Z")
    assert end > start
    # basis 每项都是合规 Reference（含 identifier 或 reference，且必须有 display）
    for b in ra["basis"]:
        assert ("identifier" in b) or ("reference" in b)
        assert "display" in b
    # qualitativeRisk 用的是 FHIR 标准词汇
    assert pred["qualitativeRisk"]["coding"][0]["code"] in {
        "negligible", "low", "moderate", "high", "certain"}
    # mitigation 是资源顶层字符串（Claude B1 修复，不能回退）
    assert isinstance(ra["mitigation"], str) and len(ra["mitigation"]) > 0
    # note 带免责声明
    assert ra["note"] and "研究" in ra["note"][0]["text"]


# ---------------------------------------------------------------- W2 C：缓存与开关
def test_shap_cache_hit_is_consistent(sample):
    """同一输入连算两次，走缓存，结果必须完全一致。"""
    from src.models.explain import _cached_shap_values
    row, _ = _ordered_row(sample)
    key = tuple(row[0].tolist())
    _cached_shap_values.cache_clear()
    a = _cached_shap_values(key)
    b = _cached_shap_values(key)
    assert a == b
    assert _cached_shap_values.cache_info().hits >= 1


def test_shap_cache_still_rejects_missing():
    """缓存不能吞掉输入校验：缺失特征必须仍然抛错。"""
    with pytest.raises(ValueError, match="缺失特征"):
        top_factors({"age": 60})
    with pytest.raises(ValueError, match="缺失特征"):
        top_factors({"age": 60})
