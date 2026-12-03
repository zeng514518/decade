"""S-C13 回归：API 层 Inf 输入的 422 响应序列化（2026-12-02 栖迟拍板方案 A）。

背景：HTTP 原始 body 注入 1e400（JSON 数字溢出为 inf）时，Pydantic ``Field(le)``
先于 ``_reject_nonfinite`` 触发 ``less_than_equal`` 校验错误，错误对象 ``input=inf``；
FastAPI 默认 ``request_validation_exception_handler`` 的 ``jsonable_encoder`` 原样保留
inf，JSONResponse 内部 ``json.dumps(allow_nan=False)`` 抛 ValueError → 服务端异常而非
干净 422。

修复：``src/api/app.py`` 注册 ``RequestValidationError`` handler，递归把非有限 float
转字符串，保持 ``{"detail": [...]}`` 响应形状不变。本测试用 ``TestClient(content=)``
发原始 body 复现并锁定该行为。

- 不依赖真实数据产物：跑在默认 synthetic 档（11 特征全必填）。
- 仅 1 个测试函数 → 全套 ``88 passed`` → ``89 passed``（12-03 S-C12a 再新增 1 条 → ``90 passed``）。
"""
import json

from fastapi.testclient import TestClient

from config import FEATURE_NAMES
from src.models.predict import FEATURE_RANGES
from src.api.app import app


def _valid_features():
    """生理合理的 synthetic 默认样本（11 特征全必填）。"""
    f = {}
    for name in FEATURE_NAMES:
        lo, hi = FEATURE_RANGES[name]
        if name in ("gender", "Gender", "age", "Age"):
            f[name] = 1
        else:
            f[name] = max(lo, min(hi, (lo + hi) / 2))
    return f


def test_inf_raw_body_returns_clean_422():
    """1e400→inf 原始 body 必须返回干净 422；既有越界/非数值/缺字段 422 契约不回归。"""
    client = TestClient(app)
    target = next(n for n in FEATURE_NAMES
                  if n not in ("gender", "Gender", "age", "Age"))

    # 1) S-C13 主用例：用 content= 发原始 body 注入 1e400，绕开 json= 的序列化。
    f = _valid_features()
    f[target] = "__INF_SENTINEL__"
    raw = json.dumps({"patient_id": "P001", "features": f}).replace(
        '"__INF_SENTINEL__"', "1e400")

    resp = client.post("/predict", content=raw,
                       headers={"Content-Type": "application/json"})
    assert resp.status_code == 422, f"期望干净 422，实际 {resp.status_code}: {resp.text[:300]}"
    data = resp.json()
    assert isinstance(data, dict) and isinstance(data.get("detail"), list)
    # inf 必须以字符串出现，且响应里不得有裸 Infinity（非法 JSON 数字）
    assert any(isinstance(err.get("input"), str) and err["input"] == "inf"
               for err in data["detail"]), f"detail 里未找到字符串化的 inf: {data['detail'][:3]}"
    assert "Infinity" not in resp.text

    # 2) 不回归：既有越界 / 非数值 / 缺字段仍 422（自定义 handler 保持默认形状）。
    bad = _valid_features(); bad[target] = 99999
    assert client.post("/predict", json={"patient_id": "P001", "features": bad}).status_code == 422
    bad = _valid_features(); bad[target] = "abc"
    assert client.post("/predict", json={"patient_id": "P001", "features": bad}).status_code == 422
    assert client.post("/predict", json={
        "patient_id": "P001", "features": {"hr_mean_6h": 1.0}}).status_code == 422
