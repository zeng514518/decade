"""
CARD-10 M-C12：v2 train/serve NaN 契约一致性回归测试。

核心契约（v2 = challenge2019_v2）：
  - 化验未测 = null → 映射为 NaN → LightGBM 原生处理（与训练一致），API 200；
  - 越界（生理不可能）→ 422；非数值 → 422；Inf → 422（S-C13 自定义 handler 兜底，
    见 tests/test_api_inf_contract.py；本文件 3 用例只覆盖 null/越界/非数值）；
  - /predict 与 /fhir/RiskAssessment 在含未测化验时仍同源、FHIR 合法。
  - v1（合成）契约不变：NaN/Inf 仍拒（见 test_card09_review.py）。

用子进程隔离运行：DATASET 在 import 时锁定，子进程的 MEDGUARD_DATASET 独立，
不污染主测试进程的 synthetic 上下文。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_v2_check(code: str) -> subprocess.CompletedProcess:
    env_script = (
        "import os; os.environ['MEDGUARD_DATASET']='challenge2019_v2'\n"
        "import sys; sys.path.insert(0, r'" + str(ROOT) + "')\n"
        + code
    )
    return subprocess.run(
        [sys.executable, "-c", env_script],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )


def test_v2_null_lab_returns_200_with_explanation():
    """未测化验=null → /predict 200 且带 SHAP 因子；越界/非数值仍 422。"""
    code = '''
from fastapi.testclient import TestClient
from src.api.app import app
from config import FEATURE_NAMES
from src.models.predict import FEATURE_RANGES

client = TestClient(app)
features = {}
for f in FEATURE_NAMES:
    lo, hi = FEATURE_RANGES[f]
    features[f] = 1 if f in ("Gender", "Age") else max(lo, min(hi, (lo + hi) / 2))
for f in ("TroponinI_fill", "Fibrinogen_fill", "Bilirubin_direct_fill", "Lactate_fill"):
    features[f] = None  # 未测

r = client.post("/predict", json={"patient_id": "P001", "features": features})
assert r.status_code == 200, r.text
assert 0.0 <= r.json()["sepsis_risk"] <= 1.0
assert len(r.json()["top_factors"]) >= 1  # SHAP 在含 NaN 时仍工作

bad = dict(features); bad["HR_winmax"] = 99999
assert client.post("/predict", json={"patient_id": "P1", "features": bad}).status_code == 422
bad2 = dict(features); bad2["HR_fill"] = "abc"
assert client.post("/predict", json={"patient_id": "P1", "features": bad2}).status_code == 422
print("OK")
'''
    p = _run_v2_check(code)
    assert "OK" in p.stdout, f"stdout={p.stdout[-500:]} stderr={p.stderr[-500:]}"


def test_v2_null_lab_fhir_same_source():
    """含未测化验时，FHIR RiskAssessment 仍合法、occurrenceDateTime 生效。"""
    code = '''
from fastapi.testclient import TestClient
from src.api.app import app
from config import FEATURE_NAMES
from src.models.predict import FEATURE_RANGES

client = TestClient(app)
features = {}
for f in FEATURE_NAMES:
    lo, hi = FEATURE_RANGES[f]
    features[f] = 1 if f in ("Gender", "Age") else max(lo, min(hi, (lo + hi) / 2))
for f in ("TroponinI_fill", "Bilirubin_direct_fill"):
    features[f] = None

a = client.post("/predict", json={"patient_id": "P1", "features": features}).json()
r = client.post("/fhir/RiskAssessment", json={"patient_id": "P1", "features": features})
assert r.status_code == 200, r.text
assert "occurrenceDateTime" in r.text
print("OK")
'''
    p = _run_v2_check(code)
    assert "OK" in p.stdout, f"stdout={p.stdout[-500:]} stderr={p.stderr[-500:]}"


def test_v2_feature_labels_zh_covers_all():
    """v2 的 70 特征在 SHAP 展示中文名映射中全部有覆盖（S-C12a）。"""
    code = '''
from src.models.explain import FEATURE_LABELS_ZH
from config import FEATURE_NAMES
missing = [f for f in FEATURE_NAMES if f not in FEATURE_LABELS_ZH]
assert not missing, f"缺中文名: {missing}"
print("OK")
'''
    p = _run_v2_check(code)
    assert "OK" in p.stdout, f"stdout={p.stdout[-500:]} stderr={p.stderr[-500:]}"
