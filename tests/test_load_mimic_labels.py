"""
load_mimic.py 标签逻辑单元测试。

背景（2026-11-18）：ChatGPT 在读任务卡时发现原排除规则 `t >= onset - 6h`
会把全部阳性样本删光（阳性恰好落在 t ∈ [onset-6h, onset)）。念安裁决修正并
把标签逻辑抽成纯函数 assign_labels()，本测试用 mock 数据验证：

  1. 阳性窗口被正确保留并打 1（旧逻辑会误删）
  2. 发病太远 / 未发病 → 阴性 0
  3. 入 ICU 时已确诊 → 剔除
  4. t >= onset（已发病）→ 剔除
  5. 边界：t == onset-6h 算阳性；t == onset 被剔除
  6. placeholder 来源 → 全 0 且不剔除

没有真实 MIMIC 数据也能跑——测的是标签定义本身，不是数据管道。
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.load_mimic import LABEL, assign_labels  # noqa: E402


def _row(subject, t, onset, intime="2020-01-01 00:00:00"):
    """构造一个最小样本行，只含标签函数需要的列。"""
    return {
        "subject_id": subject,
        "index_time": pd.Timestamp(t, tz="UTC"),
        "onset_time": pd.Timestamp(onset, tz="UTC") if onset else pd.NaT,
        "intime": pd.Timestamp(intime, tz="UTC"),
    }


def test_positive_window_survives():
    """核心回归：onset 落在 (t, t+6h] 的窗口必须保留且 label=1。
    旧逻辑会按 t >= onset-6h 把这一行删掉，导致训练集全阴性。"""
    onset = "2020-01-01 10:00:00"
    df = pd.DataFrame([
        _row(1, "2020-01-01 06:00:00", onset),   # onset-t=4h → 阳性
    ])
    out = assign_labels(df, "mimiciv_derived.sepsis3")
    assert len(out) == 1, "阳性窗口被误删——旧 bug 复现！"
    assert out[LABEL].iloc[0] == 1


def test_negative_too_far_and_no_onset():
    """发病太远（>6h）或全程未发病 → 阴性 0，且窗口保留。"""
    df = pd.DataFrame([
        _row(1, "2020-01-01 00:00:00", "2020-01-01 20:00:00"),  # 20h 后发病
        _row(2, "2020-01-01 06:00:00", None),                     # 未发病
    ])
    out = assign_labels(df, "mimiciv_derived.sepsis3")
    assert len(out) == 2
    assert (out[LABEL] == 0).all()


def test_septic_at_admission_excluded():
    """入 ICU 时（intime）已发病 → 该 stay 所有窗口剔除。"""
    df = pd.DataFrame([
        _row(1, "2020-01-01 06:00:00", "2020-01-01 00:00:00",  # onset == intime
             intime="2020-01-01 00:00:00"),
        _row(2, "2020-01-01 06:00:00", "2020-01-01 23:00:00",  # 对照：正常 stay
             intime="2020-01-01 00:00:00"),
    ])
    out = assign_labels(df, "mimiciv_derived.sepsis3")
    assert set(out["subject_id"]) == {2}, "入 ICU 已确诊的 stay 未被剔除"


def test_after_onset_excluded():
    """t >= onset（窗口起点已发病）→ 剔除，避免预测已发生的病。"""
    df = pd.DataFrame([
        _row(1, "2020-01-01 12:00:00", "2020-01-01 10:00:00"),  # t > onset
        _row(2, "2020-01-01 10:00:00", "2020-01-01 10:00:00"),  # t == onset
    ])
    out = assign_labels(df, "mimiciv_derived.sepsis3")
    assert len(out) == 0, "已发病窗口未被剔除"


def test_boundary_onset_minus_6h_is_positive():
    """边界：t == onset-6h（恰好提前 6h）算阳性，因为窗口是 (t, t+6h] 闭右。"""
    onset = "2020-01-01 12:00:00"
    df = pd.DataFrame([
        _row(1, "2020-01-01 06:00:00", onset),  # t = onset-6h
    ])
    out = assign_labels(df, "mimiciv_derived.sepsis3")
    assert len(out) == 1
    assert out[LABEL].iloc[0] == 1, "t=onset-6h 边界应为阳性"


def test_mixed_batch_keeps_both_classes():
    """混合批次：阳性、阴性、应剔除同时存在 → 保留的正负样本都正确。"""
    df = pd.DataFrame([
        _row(1, "2020-01-01 06:00:00", "2020-01-01 10:00:00"),  # 阳性
        _row(2, "2020-01-01 06:00:00", "2020-01-01 20:00:00"),  # 阴性（太远）
        _row(3, "2020-01-01 06:00:00", None),                     # 阴性（无onset）
        _row(4, "2020-01-01 12:00:00", "2020-01-01 10:00:00"),  # 剔除（已发病）
    ])
    out = assign_labels(df, "mimiciv_derived.sepsis3")
    assert set(out["subject_id"]) == {1, 2, 3}
    by_id = out.set_index("subject_id")[LABEL].to_dict()
    assert by_id[1] == 1 and by_id[2] == 0 and by_id[3] == 0


def test_placeholder_all_zero_no_exclusion():
    """placeholder 来源：非临床用途，全 0 且不剔除任何行。"""
    df = pd.DataFrame([
        _row(1, "2020-01-01 06:00:00", "2020-01-01 10:00:00"),
        _row(2, "2020-01-01 12:00:00", "2020-01-01 10:00:00"),
    ])
    out = assign_labels(df, "placeholder")
    assert len(out) == 2, "placeholder 模式不应剔除行"
    assert (out[LABEL] == 0).all()


def test_empty_onset_query_yields_all_negative():
    """ChatGPT P1-05（2026-11-20）：onset 查询返回空表（全 NaT）时的行为。

    assign_labels 层：全阴性 0，窗口不剔除。真正的"空表 Warning + 拒绝"在
    build_dataset 层（本次已加，见 load_mimic.py）；此处锁定纯函数的边界行为，
    防止有人误改 NaT 处理逻辑。注意：全阴性无临床意义，靠 label_source 与上层校验区分。
    """
    df = pd.DataFrame([
        _row(1, "2020-01-01 06:00:00", None),  # onset_time = NaT
        _row(2, "2020-01-01 12:00:00", None),
    ])
    out = assign_labels(df, "mimiciv_derived.sepsis3")
    assert len(out) == 2
    assert (out[LABEL] == 0).all()


def test_last_window_censoring_marked_pending():
    """ChatGPT P1-08（2026-11-20，待真实数据确认）：末窗口出科观察期。

    当前 grid 只要求 index_time<=outtime，不要求 +6h<=outtime。本测试构造
    "index_time 距 outtime 仅 1h"的末窗口：assign_labels 会按 6h horizon 判阴性，
    但其后 5h 已在 ICU 之外——这是删失(censoring)，阴性不可靠。
    本测试**锁定当前行为并记录限制**，不 Pretend 已解决；真实数据阶段按
    docs/OPEN_ISSUES.md P1-08 定义删失口径（倾向剔除或标记 censored=1）。
    """
    df = pd.DataFrame([
        _row(1, "2020-01-01 11:00:00", None),  # 假设 outtime=12:00，预测期 (11,17] 仅 1h 在科内
    ])
    out = assign_labels(df, "mimiciv_derived.sepsis3")
    assert len(out) == 1 and out[LABEL].iloc[0] == 0  # 当前逻辑：无 onset → 阴性
    # 限制已在 docs/OPEN_ISSUES.md 登记，此处不断言"已处理"，保持诚实。
