"""
把模型输出封装成 FHIR R4 RiskAssessment 资源。

不是简单换个 JSON key —— 每个字段都承载临床语义：
  subject            哪个患者
  occurrenceDateTime 什么时刻发出预测（索引时刻，FHIR R4 occurrence[x]）
  basis              基于哪些临床观测（FHIR R4 Reference + identifier 占位，
                     真实数据阶段替换为 Observation/<id>；display 带中文名与 SHAP 值）
  probabilityDecimal 校准后的风险概率
  whenPeriod         未来 6h 预测窗口
  mitigation         建议动作（顶层 string，预警→临床动作闭环）

遵循 Claude 评审 REVIEW_CLAUDE 的 B1/B2/M2/M3/S1/S2/S3 修复。
"""
from datetime import datetime, timezone, timedelta
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import HORIZON_HOURS, DISCLAIMER
from src.models.predict import MODEL_VERSION, risk_level

# SNOMED CT "Sepsis (disorder)" 现行 active 码（Claude 评审 B2 核实）
SNOMED_SEPSIS = "91302008"
SNOMED_SYSTEM = "http://snomed.info/sct"


def qual_risk(p: float, threshold: float | None = None) -> str:
    """FHIR risk-probability 词汇：negligible/low/moderate/high/certain。

    修复 S3：与 predict.risk_level 共用同一套阈值锚点，不再硬编码 0.3/0.6。
    分级锚定决策阈值——风险相对阈值的高低才有临床意义。
    """
    level = risk_level(p, threshold)
    return {"low": "low", "medium": "moderate", "high": "high"}[level]


def _sanitize_id(pid: str) -> str:
    """修复 S2：FHIR id / reference 只允许安全字符；S6：限制长度 + 空串兜底。

    FHIR id 上限 64 字符；本模块 id 前缀 `ra-sepsis-` 占 10 字符，故截断到 54。
    """
    safe = re.sub(r"[^A-Za-z0-9\-.]", "_", str(pid))[:54]
    return safe or "unknown"


def build_risk_assessment(patient_id: str, risk: float,
                          index_time: datetime | None = None,
                          top_factors: list | None = None,
                          threshold: float | None = None) -> dict:
    t = index_time or datetime.now(timezone.utc)
    # 修复 S1：naive datetime 补 UTC 时区，保证 FHIR dateTime 带时区
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    t_iso = t.isoformat().replace("+00:00", "Z")
    end_iso = (t + timedelta(hours=HORIZON_HOURS)).isoformat().replace("+00:00", "Z")
    top_factors = top_factors or []
    pid = _sanitize_id(patient_id)

    # FHIR R4 合规：basis 是 Reference 列表，不是裸 display 字符串。
    # 真实数据阶段应替换为 Observation/<id> 引用；当前合成数据无真实 Observation，
    # 用 identifier 占位（system 标明这是模型特征而非临床观测），保持结构合法、语义诚实。
    FEX_SYSTEM = "urn:medguard:model-feature"
    basis = [{
        "identifier": {"system": FEX_SYSTEM, "value": f["feature"]},
        "display": f"{f.get('label_zh', f['feature'])} "
                   f"({f['feature']}, SHAP {f.get('shap_value', 0):+.4f})",
    } for f in top_factors[:3]]
    # rationale 写入 SHAP 数值，让 FHIR 报文自带可读依据（方向与量级都在）。
    rationale = "; ".join(
        f"{f['feature']} ({f.get('direction', '')}, SHAP {f.get('shap_value', 0):+.4f})"
        for f in top_factors[:3]
    )

    # 修复 M3：模型是 physiology-only，不含感染信号，口径为"脓毒症相关急性生理恶化"，
    # 不直接宣称 Sepsis-3 onset（严格 Sepsis-3 需疑似感染 + SOFA≥2）。
    code_text = "Acute physiological deterioration associated with sepsis (sepsis-surrogate; physiology-only)"

    return {
        "resourceType": "RiskAssessment",
        "id": f"ra-sepsis-{pid}",
        "status": "final",
        # 修复 M4：91302008 仅用于 code（评估类型=脓毒症风险相关），
        # display 明确标注 surrogate，避免机器读码当成"确诊"。
        "code": {"coding": [{
            "system": SNOMED_SYSTEM,
            "code": SNOMED_SEPSIS,
            "display": "Sepsis-associated risk (physiology-only surrogate, not a diagnosis)",
        }], "text": code_text},
        "subject": {"reference": f"Patient/{pid}"},
        # 修复 B1：FHIR R4 RiskAssessment 的评估时刻字段是 occurrence[x]，
        # 没有 effectiveDateTime（那是 Condition/MedicationStatement 的字段）。
        "occurrenceDateTime": t_iso,
        "method": {"text": f"MedGuard-ICU LightGBM {MODEL_VERSION} (physiology-only)"},
        "basis": basis,
        "prediction": [{
            # 修复 M4：outcome 不再用 91302008 确诊码描述 surrogate 结局。
            # CodeableConcept 允许只有 text——诚实描述"脓毒症相关急性生理恶化风险"，
            # 待 SNOMED 授权码库/Challenge 2019 标签口径确定后再补精确码。
            "outcome": {"text": f"Sepsis-associated acute physiological deterioration "
                                f"within {HORIZON_HOURS}h (physiology-only surrogate, not a diagnosis)"},
            "probabilityDecimal": round(risk, 4),
            "qualitativeRisk": {"coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/risk-probability",
                "code": qual_risk(risk, threshold),
            }]},
            "whenPeriod": {"start": t_iso, "end": end_iso},
            # 修复 S5：关解释时不能再指向不存在的 explanation 输出。
            "rationale": rationale or "Explanation disabled by request.",
        }],
        # 修复 B1：mitigation 是资源顶层 string，不在 prediction 内，也不是 CodeableConcept
        "mitigation": "复查乳酸、血培养，评估抗生素与血流动力学（演示建议）",
        "note": [{"text": DISCLAIMER}],
    }
