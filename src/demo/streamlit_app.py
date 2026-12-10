"""
Streamlit 演示界面：输入体征 → 风险仪表盘 → FHIR 报文预览。

MVP 阶段直接进程内调用 predict.py（不起两个服务）。
想演示真实 HTTP 闭环时，把 predict(...) 换成 requests.post('/predict')。

启动：streamlit run src/demo/streamlit_app.py
"""
import csv
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from config import (FEATURE_NAMES, DISCLAIMER, DATASET,
                    NORMAL_RANGES_V1, NORMAL_RANGES_V2_BASE)
from src.models.predict import predict, FEATURE_RANGES
from src.models.explain import FEATURE_LABELS_ZH
from src.api.fhir import build_risk_assessment

# ===== 高风险人群登记簿：进程内持久化到项目目录（Streamlit 无浏览器 localStorage）=====
# 仅存合成样例的演示记录，不含任何真实患者数据。
_LEDGER_PATH = Path(__file__).resolve().parents[2] / "reports" / "highrisk_ledger.json"
_MAX_LEDGER = 50
_LV_ZH = {"high": "高风险", "medium": "中风险", "low": "低风险"}


def _load_ledger():
    try:
        if _LEDGER_PATH.exists():
            data = json.loads(_LEDGER_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
    except Exception:
        pass
    return []


def _save_ledger(rows):
    try:
        _LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        _LEDGER_PATH.write_text(json.dumps(rows[:_MAX_LEDGER], ensure_ascii=False, indent=2),
                                encoding="utf-8")
    except Exception as exc:
        st.caption(f"登记簿写入失败：{exc}")


def _record_risk(rows, result, pid, auto):
    """入簿一条。auto=True 时按网页版规则去重：同患者同风险已在簿首则跳过。"""
    risk = result["sepsis_risk"]
    if auto and rows and rows[0].get("pid") == pid \
            and abs(float(rows[0].get("risk", -1)) - risk) < 1e-9:
        return rows
    facs = result.get("top_factors") or []
    top1 = "—"
    if facs:
        f0 = facs[0]
        sv = float(f0.get("shap_value", 0.0))
        lbl = f0.get("label_zh") or f0.get("feature") or "—"
        top1 = f"{lbl}（{'+' if sv >= 0 else ''}{sv:.4f}）"
    rows.insert(0, {
        "pid": pid, "risk": risk, "level": result["alert_level"],
        "thr": result["decision_threshold"], "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "top1": top1, "src": "自动" if auto else "手动",
    })
    return rows[:_MAX_LEDGER]


def _ledger_csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["患者ID", "风险", "等级", "决策阈值", "标识时间", "主要推动因子", "来源"])
    for r in rows:
        writer.writerow([
            r.get("pid", ""), f"{float(r.get('risk', 0)) * 100:.2f}%",
            _LV_ZH.get(r.get("level"), r.get("level", "")), r.get("thr", ""),
            r.get("time", ""), r.get("top1", ""), r.get("src", ""),
        ])
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


st.set_page_config(page_title="MedGuard-ICU 脓毒症相关风险预警", layout="wide")
if "ledger" not in st.session_state:
    st.session_state.ledger = _load_ledger()

st.title("MedGuard-ICU｜脓毒症相关急性生理恶化预警原型")
_ds_tag = {"synthetic": "合成数据演示", "challenge2019": "Challenge 2019 真实数据（v1）",
           "challenge2019_v2": "Challenge 2019 真实数据（v2 增强版）"}.get(DATASET, DATASET)
st.caption(f"研究原型，{_ds_tag}。physiology-only 模型预测的是急性生理恶化风险（sepsis-surrogate），"
           f"不含感染信号，非严格 Sepsis-3 onset。{DISCLAIMER}")

# 默认值取自正常范围，方便演示"调高乳酸→风险上升"
defaults = dict(hr_mean_6h=82.0, map_mean_6h=78.0, spo2_mean_6h=97.0,
                temp_max_6h=37.0, rr_mean_6h=17.0, lactate_max_6h=1.2,
                wbc_mean_6h=9.0, creatinine_mean_6h=1.0,
                urine_output_6h=1100.0, age=62, gender=0)

_V1_SLIDERS = {
    "hr_mean_6h": ("心率 6h 均值 (bpm)", 40.0, 180.0),
    "map_mean_6h": ("平均动脉压 6h 均值 (mmHg)", 30.0, 140.0),
    "spo2_mean_6h": ("血氧饱和度 6h 均值 (%)", 80.0, 100.0),
    "temp_max_6h": ("体温 6h 最高 (℃)", 34.0, 42.0),
    "rr_mean_6h": ("呼吸频率 6h 均值 (/min)", 8.0, 45.0),
    "lactate_max_6h": ("乳酸 6h 最高 (mmol/L)", 0.3, 12.0),
    "wbc_mean_6h": ("白细胞 6h 均值 (10⁹/L)", 1.0, 40.0),
    "creatinine_mean_6h": ("肌酐 6h 均值 (mg/dL)", 0.2, 8.0),
    "urine_output_6h": ("6h 尿量 (mL)", 0.0, 3500.0),
    "age": ("年龄", 18, 100),
    "gender": ("性别 (0=女, 1=男)", 0, 1),
}

def _normal_text(feature: str) -> str:
    """返回滑块 label 的正常区间后缀；无区间（年龄/性别）返回空串。

    正常区间来自 config 的演示常量，不是模型/评估口径——只做 UI 对照。
    """
    if DATASET == "challenge2019_v2":
        _base = (feature[:-7] if feature.endswith("_winmax")
                 else feature[:-5] if feature.endswith("_fill") else feature)
        _rng = NORMAL_RANGES_V2_BASE.get(_base)
    else:
        _rng = NORMAL_RANGES_V1.get(feature)
    if not _rng:
        return ""
    lo, hi, unit = _rng
    return f"　正常 {lo:g}–{hi:g}{(' ' + unit) if unit else ''}"


if DATASET == "challenge2019_v2":
    # CARD-10 S-C12a：v2 的 70 特征从 FEATURE_NAMES + FEATURE_RANGES 动态生成，
    # 不再写死 v1 的 11 字段（原来会 KeyError）。中文名复用 SHAP 展示映射。
    sliders = {}
    for _f in FEATURE_NAMES:
        _lo, _hi = FEATURE_RANGES[_f]
        _label = f"{FEATURE_LABELS_ZH.get(_f, _f)} (`{_f}`){_normal_text(_f)}"
        sliders[_f] = (_label, float(_lo), float(_hi))
    # 默认值取正常区间中点（原代码取量程中点，心率/血氧/体温一打开全是异常值，
    # 与上方注释"默认值取自正常范围"矛盾）——贴近正常，方便调向异常看风险上升。
    defaults = {}
    for _f in FEATURE_NAMES:
        _base = ("" if _f in ("Age", "Gender") else
                 _f[:-7] if _f.endswith("_winmax") else
                 _f[:-5] if _f.endswith("_fill") else _f)
        _rng = NORMAL_RANGES_V2_BASE.get(_base)
        if _rng:
            defaults[_f] = max(sliders[_f][1], min(sliders[_f][2], (_rng[0] + _rng[1]) / 2))
        else:
            defaults[_f] = max(sliders[_f][1], min(sliders[_f][2],
                        (sliders[_f][1] + sliders[_f][2]) / 2))
    defaults["Gender"] = 1
    defaults["Age"] = 65
else:
    sliders = {k: (f"{v[0]}{_normal_text(k)}", v[1], v[2]) for k, v in _V1_SLIDERS.items()}
    defaults = dict(hr_mean_6h=82.0, map_mean_6h=78.0, spo2_mean_6h=97.0,
                    temp_max_6h=37.0, rr_mean_6h=17.0, lactate_max_6h=1.2,
                    wbc_mean_6h=9.0, creatinine_mean_6h=1.0,
                    urine_output_6h=1100.0, age=62, gender=0)

st.sidebar.header("患者窗口内体征（过去 6h）")
st.sidebar.caption("滑块旁的「正常」为成人常见参考区间，仅供演示对照，"
                   "非临床阈值、不参与模型判定。")
features = {}
for key in FEATURE_NAMES:
    label, lo, hi = sliders[key]
    if key in ("gender", "Gender"):
        features[key] = st.sidebar.selectbox(label, [0, 1], index=int(defaults[key]))
    elif key in ("age", "Age"):
        features[key] = st.sidebar.slider(label, int(lo), int(hi), int(defaults[key]))
    else:
        features[key] = st.sidebar.slider(label, float(lo), float(hi), float(defaults[key]))

pid = st.sidebar.text_input("患者 ID", "P00123")

result = predict(features)
risk = result["sepsis_risk"]
level = result["alert_level"]

# 高风险自动标识 + 自动入簿。
# Streamlit 每次交互都会整页重跑，用签名去重：同一 pid+风险+等级只自动入簿一次，
# 参数被改动产生新结果时才会再次入簿（与网页版"同患者同风险已在簿首不重复"一致）。
_auto_sig = (pid, round(risk, 9), level)
if level == "high" and st.session_state.get("_last_auto_sig") != _auto_sig:
    st.session_state.ledger = _record_risk(st.session_state.ledger, result, pid, True)
    _save_ledger(st.session_state.ledger)
    st.session_state._last_auto_sig = _auto_sig
elif level != "high":
    st.session_state._last_auto_sig = None

col1, col2 = st.columns([1, 2])
with col1:
    st.metric("脓毒症相关恶化风险", f"{risk:.1%}")
    color = {"high": "🔴", "medium": "🟠", "low": "🟢"}.get(level, "⚪")
    st.write(f"{color} 告警等级：**{level}**")
    if level == "high":
        st.error("🚨 已标识为高风险人群，并自动登记入簿（见下方登记簿）")
    st.write(f"决策阈值：{result['decision_threshold']}")
    st.caption(f"模型版本：{result['model_version']}")
with col2:
    st.subheader("解读")
    if risk >= result["decision_threshold"]:
        st.warning("风险超过阈值：建议复查乳酸、血培养，评估抗生素治疗（演示建议）")
    else:
        st.info("风险低于阈值：继续常规监测")
    st.write("试着把侧栏的 **乳酸** 或 **平均动脉压** 调向异常方向，观察风险变化。")

    st.markdown("**本次预警的主要依据（SHAP Top 3）**")
    for f in result.get("top_factors", []):
        arrow = "↑ 推高" if f["direction"] == "increase_risk" else "↓ 拉低"
        st.write(f"- {f['label_zh']}（`{f['feature']}`）：{arrow}风险 "
                 f"({f['shap_value']:+.3f})")

st.divider()
st.subheader("FHIR R4 RiskAssessment 报文预览")
ra = build_risk_assessment(pid, risk, datetime.now(timezone.utc),
                           top_factors=result.get("top_factors"),
                           threshold=result["decision_threshold"])
st.code(json.dumps(ra, ensure_ascii=False, indent=2), language="json")
st.caption("这是差异化亮点：模型输出被封装成临床系统可消费的标准资源；"
           "其中 basis 字段直接引用上方 SHAP 的主要依据，做到解释—依据—接口三者一致。")

# ===== 高风险人群登记簿（与网页版同款功能）=====
st.divider()
st.subheader(f"高风险人群登记簿 · 已标识 {len(st.session_state.ledger)} 人")
st.caption("预测为「高风险」时自动标识并入簿；也可手动登记当前结果。"
           "记录仅保存在本机项目的 reports 目录，为合成样例，不含任何真实患者数据。"
           f"最多保留 {_MAX_LEDGER} 条。")

_ledger = st.session_state.ledger
btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])
with btn_col1:
    if st.button("登记当前结果", width="stretch"):
        st.session_state.ledger = _record_risk(st.session_state.ledger, result, pid, False)
        _save_ledger(st.session_state.ledger)
        st.rerun()
with btn_col2:
    st.download_button("导出 CSV", data=_ledger_csv_bytes(_ledger),
                       file_name="高风险人群登记.csv", mime="text/csv",
                       width="stretch", disabled=not _ledger)
with btn_col3:
    if st.button("清空登记簿", width="stretch"):
        st.session_state.ledger = []
        st.session_state._last_auto_sig = None
        _save_ledger([])
        st.rerun()

if not _ledger:
    st.info("暂无记录。运行预测并把体温调到 38℃ 以上可触发高风险自动标识。")
else:
    import pandas as pd
    _rows = [{
        "患者 ID": r.get("pid", ""),
        "风险": f"{float(r.get('risk', 0)) * 100:.1f}%",
        "等级": _LV_ZH.get(r.get("level"), r.get("level", "")),
        "标识时间": r.get("time", ""),
        "主要推动因子": r.get("top1", ""),
        "来源": r.get("src", ""),
    } for r in _ledger]
    st.dataframe(pd.DataFrame(_rows), width="stretch", hide_index=True)
    # 单条删除：用下拉选择序号
    _del_idx = st.selectbox("删除指定记录", options=range(len(_ledger)),
                            format_func=lambda i: f"#{i + 1}  {_ledger[i].get('pid', '')}  "
                                                  f"{_ledger[i].get('time', '')}",
                            key="ledger_del_sel")
    if st.button("删除选中记录"):
        st.session_state.ledger.pop(_del_idx)
        _save_ledger(st.session_state.ledger)
        st.rerun()
