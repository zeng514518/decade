"""
CARD-09 Claude 评审修复的回归测试（2026-11-25）。

逐条锁定裁决表中成立的 B/M/S：
  B1 occurrenceDateTime  /  M1 base 与调用顺序无关  /  M2 list 格式取阳性类
  M3 反事实粗扫 + 单调声明  /  M4 outcome 无确诊码  /  S1 prob_threshold 改名
  S2 NaN/Inf 拒绝  /  S3 显式 raw + pin  /  S5 rationale 文案  /  S6 id 长度
"""
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*LightGBM binary classifier.*")

from config import FEATURE_NAMES  # noqa: E402
from src.models.predict import _load  # noqa: E402
from src.models import explain as ex  # noqa: E402
from src.api.fhir import build_risk_assessment, _sanitize_id  # noqa: E402


@pytest.fixture
def sample():
    f = {k: 1.0 for k in FEATURE_NAMES}
    f.update(hr_mean_6h=125.0, map_mean_6h=55.0, spo2_mean_6h=91.0,
             lactate_max_6h=5.0, wbc_mean_6h=16.0, age=74.0, gender=1)
    return f


# ---- M1：base 取值不依赖 shap_values 的副作用 ----
def test_base_value_order_independent():
    """新建 explainer 后未调 shap_values 时，float(expected_value) 会抛 TypeError；
    _base_value() 必须两种形状都能取到且与调用顺序无关。"""
    model, _, _ = _load()
    import shap
    fresh = shap.TreeExplainer(model, model_output="raw")
    assert np.asarray(fresh.expected_value).size == 1  # 新实例是 (1,) 数组
    with pytest.raises(TypeError):
        float(fresh.expected_value)  # 证明陷阱真实存在
    # 我们的封装不抛错，且与 _explainer() 的值一致
    assert np.isfinite(ex._base_value())


def test_explain_prediction_without_prior_shap_call():
    """清空缓存后首次直接解释，不应因 base 取值失败。"""
    ex._explainer.cache_clear()
    ex._cached_shap_values.cache_clear()
    f = {k: 1.0 for k in FEATURE_NAMES}
    out = ex.explain_prediction(f)
    assert out["additivity_check"]["passed"] is True


# ---- M2：list of ndarray 格式取阳性类，不取错特征轴 ----
def test_positive_class_values_single_array():
    arr = np.arange(22, dtype=float).reshape(2, 11)
    got = ex._positive_class_values(arr)
    assert got.shape == (2, 11)
    np.testing.assert_array_equal(got, arr)


def test_positive_class_values_list_format():
    """模拟 shap 未来返回 [neg(1,f), pos(1,f)]：必须取第 2 个（阳性类）。"""
    neg = np.full((1, 11), -9.0)
    pos = np.full((1, 11), 3.0)
    got = ex._positive_class_values([neg, pos])
    assert got.shape == (1, 11)
    np.testing.assert_array_equal(got, pos)


def test_positive_class_values_bad_shape_raises():
    with pytest.raises(ValueError, match="形状异常"):
        ex._positive_class_values(np.zeros((2, 3, 4)))


# ---- S3：显式 model_output=raw，加性仍成立 ----
def test_explainer_uses_raw_output():
    model, _, _ = _load()
    row = np.array([[1.0] * len(FEATURE_NAMES)])
    sv = np.asarray(ex._positive_class_values(ex._explainer().shap_values(row)))
    base = ex._base_value()
    raw = float(model.predict(row, raw_score=True)[0])
    assert abs(base + sv.sum() - raw) < 1e-6


# ---- S2：NaN / Inf 拒绝 ----
def test_nan_and_inf_rejected():
    f = {k: 1.0 for k in FEATURE_NAMES}
    f["lactate_max_6h"] = float("nan")
    with pytest.raises(ValueError, match="有限数值"):
        ex._ordered_row(f)
    f["lactate_max_6h"] = float("inf")
    with pytest.raises(ValueError, match="有限数值"):
        ex._ordered_row(f)


# ---- S1 + M3：counterfactual 参数改名与粗扫声明 ----
def test_counterfactual_prob_threshold_rename(sample):
    f = dict(sample)
    f.update(hr_mean_6h=160.0, map_mean_6h=95.0, spo2_mean_6h=99.0,
             lactate_max_6h=2.0, age=45.0)
    hint = ex.counterfactual_hint(f, "lactate_max_6h", prob_threshold=0.2)
    assert "prob_threshold" in hint and "target" not in hint
    assert hint["prob_threshold"] == 0.2
    assert "单调" in hint["note"] and "粗扫" in hint["note"]


def test_counterfactual_still_finds_crossing(sample):
    """粗扫不能破坏原有能力：端点能跨阈值时 crossed=True 且给出 needed_value。"""
    f = dict(sample)
    f.update(hr_mean_6h=160.0, map_mean_6h=95.0, spo2_mean_6h=99.0,
             lactate_max_6h=2.0, age=45.0)
    hint = ex.counterfactual_hint(f, "lactate_max_6h")
    assert hint["crossed"] is True
    changed = dict(f)
    changed["lactate_max_6h"] = hint["needed_value"]
    from src.models.predict import predict
    assert predict(changed, with_explanation=False)["sepsis_risk"] < hint["prob_threshold"]


# ---- B1 + M4 + S5 + S6：FHIR 结构与文案 ----
def test_fhir_b1_occurrence_and_no_effective():
    ra = build_risk_assessment("P001", 0.5, index_time=datetime(2026, 11, 25, 21, 0, tzinfo=timezone.utc))
    assert "occurrenceDateTime" in ra
    assert "effectiveDateTime" not in ra


def test_fhir_m4_outcome_no_diagnosis_code():
    ra = build_risk_assessment("P001", 0.5)
    outcome = ra["prediction"][0]["outcome"]
    assert "coding" not in outcome
    assert "surrogate" in outcome["text"]
    assert "not a diagnosis" in outcome["text"]
    # code 层保留 91302008 但 display 标明 surrogate
    assert "surrogate" in ra["code"]["coding"][0]["display"]


def test_fhir_s5_rationale_when_disabled():
    ra = build_risk_assessment("P001", 0.5, top_factors=[])
    assert "disabled" in ra["prediction"][0]["rationale"].lower()


def test_fhir_s6_id_length_and_empty():
    long_id = "X" * 200
    ra = build_risk_assessment(long_id, 0.5)
    assert len(ra["id"]) <= 64
    ra2 = build_risk_assessment("", 0.5)
    assert "unknown" in ra2["id"]
