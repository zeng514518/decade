#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MedGuard-ICU: MIMIC-IV 6-hour window loader.

Requires: pandas, pyarrow, google-cloud-bigquery.
Optional: db-dtypes.
No patient-level rows are printed or logged.
"""
from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

LOG = logging.getLogger("load_mimic")

FEATURE_NAMES = [
    "hr_mean_6h", "map_mean_6h", "spo2_mean_6h", "temp_max_6h",
    "rr_mean_6h", "lactate_max_6h", "wbc_mean_6h",
    "creatinine_mean_6h", "urine_output_6h", "age", "gender",
]
LABEL = "sepsis_label"
SUBJECT = "subject_id"
TRACE_COLUMNS = ["hadm_id", "stay_id", "index_time"]
OUTPUT_COLUMNS = [SUBJECT] + FEATURE_NAMES + [LABEL] + TRACE_COLUMNS + ["label_source"]

# Common MIMIC-IV v2.x IDs. At runtime the dictionary tables are queried and
# the discovered labels are recorded; candidate IDs are intersected with them.
CHART_CANDIDATES = {
    "hr": [220045],
    "map": [220052, 220181, 225312],
    "spo2": [220277],
    "temp_c": [223762],
    "temp_f": [223761],
    "rr": [220210, 224690],
}
LAB_CANDIDATES = {
    "lactate": [50813, 52442],
    "wbc": [51300, 51301],
    "creatinine": [50912, 52024],
}
URINE_ITEMIDS = [
    226559, 226560, 226561, 226584, 226563, 226564,
    226565, 226567, 226557, 226558, 227488, 227489,
]

@dataclass
class Settings:
    project_id: str
    dataset_hosp: str = "physionet-data.mimiciv_v3_1_hosp"
    dataset_icu: str = "physionet-data.mimiciv_v3_1_icu"
    derived_dataset: str = "physionet-data.mimiciv_derived"
    output: str = "data/processed/mimic_samples.parquet"
    start_date: str = "2008-01-01"
    end_date: str = "2024-12-31"
    max_bytes_billed: int = 100 * 1024**3
    # 2026-11-19 修复（ChatGPT 静态审查 P0-02）：原默认 True 但从未被任何
    # _run_query 调用读取，用户会误以为"默认只审查不执行"。现改为默认 False
    # （正常生成数据），并由 CLI --dry-run 显式开启全流程只估算模式。
    dry_run: bool = False
    allow_placeholder: bool = True

def _bq_client(project_id: str):
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise RuntimeError(
            "缺少 google-cloud-bigquery。请安装：pip install google-cloud-bigquery"
        ) from exc
    return bigquery, bigquery.Client(project=project_id)

def _run_query(client, sql: str, *, max_bytes: int, dry_run: bool = False) -> pd.DataFrame:
    """Dry-run first; reject estimated scans >100 GiB before execution."""
    from google.cloud import bigquery
    # 2026-11-19 修复（ChatGPT P0-03）：显式锁定 Standard SQL，避免依赖客户端默认值。
    cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False,
                                  use_legacy_sql=False)
    estimate = client.query(sql, job_config=cfg).total_bytes_processed or 0
    LOG.info("SQL dry-run estimate: %.2f GiB", estimate / 1024**3)
    if estimate > max_bytes:
        raise RuntimeError(
            f"查询预估扫描 {estimate / 1024**3:.1f} GiB，超过限制 "
            f"{max_bytes / 1024**3:.1f} GiB；已中止，未执行。"
        )
    if dry_run:
        return pd.DataFrame()
    job_cfg = bigquery.QueryJobConfig(maximum_bytes_billed=max_bytes,
                                      use_legacy_sql=False)
    return client.query(sql, job_config=job_cfg).to_dataframe()

def _table_exists(client, table: str) -> bool:
    try:
        client.get_table(table)
        return True
    except Exception:
        return False

def _discover_itemids(client, s: Settings) -> Tuple[Dict[str, List[int]], Dict[str, List[int]], pd.DataFrame, pd.DataFrame]:
    """Resolve IDs against dictionary tables; retain only known candidate concepts."""
    chart_sql = f"""
    SELECT itemid, label, category, unitname, linksto
    FROM `{s.dataset_icu}.d_items`
    WHERE itemid IN UNNEST([{','.join(str(x) for xs in CHART_CANDIDATES.values() for x in xs)}])
    """
    lab_sql = f"""
    SELECT itemid, label, fluid, category
    FROM `{s.dataset_hosp}.d_labitems`
    WHERE itemid IN UNNEST([{','.join(str(x) for xs in LAB_CANDIDATES.values() for x in xs)}])
    """
    chart = _run_query(client, chart_sql, max_bytes=s.max_bytes_billed)
    labs = _run_query(client, lab_sql, max_bytes=s.max_bytes_billed)
    chart_ids, lab_ids = {}, {}
    for key, ids in CHART_CANDIDATES.items():
        chart_ids[key] = sorted(set(chart.loc[chart.itemid.isin(ids), "itemid"].astype(int).tolist()))
    for key, ids in LAB_CANDIDATES.items():
        lab_ids[key] = sorted(set(labs.loc[labs.itemid.isin(ids), "itemid"].astype(int).tolist()))
    required = ["hr", "map", "spo2", "temp_c", "temp_f", "rr"]
    missing = [k for k in required if not chart_ids.get(k)]
    missing_lab = [k for k in lab_ids if not lab_ids[k]]
    if missing or missing_lab:
        LOG.warning("字典表未确认的候选概念：chart=%s labs=%s", missing, missing_lab)
    return chart_ids, lab_ids, chart, labs

def _stays_query(s: Settings) -> str:
    return f"""
    SELECT
      i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime,
      p.gender, p.anchor_age
    FROM `{s.dataset_icu}.icustays` i
    JOIN `{s.dataset_hosp}.patients` p USING (subject_id)
    WHERE DATE(i.intime) BETWEEN DATE('{s.start_date}') AND DATE('{s.end_date}')
      AND i.intime IS NOT NULL AND i.outtime IS NOT NULL AND i.outtime > i.intime
    """

def _onset_query(s: Settings) -> Tuple[str, str]:
    derived = f"""
    SELECT subject_id, stay_id, MIN(sofa_time) AS onset_time
    FROM `{s.derived_dataset}.sepsis3`
    WHERE sepsis3 = TRUE
    GROUP BY subject_id, stay_id
    """
    # Compatible fallback using the official derived SOFA and suspicion_of_infection
    # concepts. This intentionally does not replace Sepsis-3 with ICD diagnosis codes.
    fallback = f"""
    WITH sofa AS (
      SELECT stay_id, endtime, sofa_24hours AS sofa_score
      FROM `{s.derived_dataset}.sofa`
      WHERE sofa_24hours >= 2
    ), soi AS (
      SELECT stay_id, suspected_infection_time
      FROM `{s.derived_dataset}.suspicion_of_infection`
      WHERE stay_id IS NOT NULL AND suspected_infection = 1
    )
    SELECT soi.stay_id, MIN(sofa.endtime) AS onset_time
    FROM soi JOIN sofa USING (stay_id)
    WHERE sofa.endtime BETWEEN
      DATETIME_SUB(soi.suspected_infection_time, INTERVAL 48 HOUR)
      AND DATETIME_ADD(soi.suspected_infection_time, INTERVAL 24 HOUR)
    GROUP BY soi.stay_id
    """
    return derived, fallback

def _event_query(s: Settings, chart_ids: Dict[str, List[int]], lab_ids: Dict[str, List[int]]) -> str:
    chart_all = sorted(set(x for xs in chart_ids.values() for x in xs))
    lab_all = sorted(set(x for xs in lab_ids.values() for x in xs))
    if not chart_all:
        raise RuntimeError("未能从 d_items 确认任何必需生命体征 itemid。")
    # Time partition predicates are explicit. Only required columns and itemids are read.
    chart_items = ",".join(map(str, chart_all))
    lab_items = ",".join(map(str, lab_all)) if lab_all else "-1"
    urine_items = ",".join(map(str, URINE_ITEMIDS))
    return f"""
    WITH stays AS (
      {_stays_query(s)}
    ), grid AS (
      SELECT st.*, t AS index_time
      FROM stays st,
      UNNEST(GENERATE_DATETIME_ARRAY(
        DATETIME_ADD(st.intime, INTERVAL 6 HOUR),
        st.outtime, INTERVAL 6 HOUR
      )) AS t
    ), chart AS (
      SELECT subject_id, stay_id, charttime, itemid, valuenum
      FROM `{s.dataset_icu}.chartevents`
      WHERE DATE(charttime) BETWEEN DATE('{s.start_date}') AND DATE('{s.end_date}')
        AND itemid IN ({chart_items})
        AND stay_id IS NOT NULL AND valuenum IS NOT NULL
    ), labs AS (
      SELECT subject_id, hadm_id, charttime, itemid, valuenum
      FROM `{s.dataset_hosp}.labevents`
      WHERE DATE(charttime) BETWEEN DATE('{s.start_date}') AND DATE('{s.end_date}')
        AND itemid IN ({lab_items})
        AND valuenum IS NOT NULL
    ), urine AS (
      SELECT stay_id, charttime,
        SUM(CASE WHEN itemid = 227488 AND value > 0 THEN -value ELSE value END) AS urine_ml
      FROM `{s.dataset_icu}.outputevents`
      WHERE DATE(charttime) BETWEEN DATE('{s.start_date}') AND DATE('{s.end_date}')
        AND itemid IN ({urine_items}) AND value IS NOT NULL
      GROUP BY stay_id, charttime
    ), chart_agg AS (
      SELECT g.subject_id, g.stay_id, g.index_time,
        AVG(IF(c.itemid = 220045 AND c.valuenum BETWEEN 1 AND 300, c.valuenum, NULL)) AS hr_mean_6h,
        AVG(IF(c.itemid IN (220052,220181,225312) AND c.valuenum BETWEEN 1 AND 250, c.valuenum, NULL)) AS map_mean_6h,
        AVG(IF(c.itemid = 220277 AND c.valuenum BETWEEN 1 AND 100, c.valuenum, NULL)) AS spo2_mean_6h,
        MAX(IF(c.itemid = 223762 AND c.valuenum BETWEEN 10 AND 50, c.valuenum,
            IF(c.itemid = 223761 AND c.valuenum BETWEEN 50 AND 120,
               (c.valuenum - 32) / 1.8, NULL))) AS temp_max_6h,
        AVG(IF(c.itemid IN (220210,224690) AND c.valuenum BETWEEN 1 AND 70, c.valuenum, NULL)) AS rr_mean_6h
      FROM grid g LEFT JOIN chart c
        ON c.stay_id = g.stay_id
       AND c.charttime > DATETIME_SUB(g.index_time, INTERVAL 6 HOUR)
       AND c.charttime <= g.index_time
      GROUP BY g.subject_id, g.stay_id, g.index_time
    ), lab_agg AS (
      SELECT g.subject_id, g.hadm_id, g.stay_id, g.index_time,
        MAX(IF(l.itemid IN ({','.join(map(str, lab_ids.get('lactate', []))) or '-1'}), l.valuenum, NULL)) AS lactate_max_6h,
        AVG(IF(l.itemid IN ({','.join(map(str, lab_ids.get('wbc', []))) or '-1'}),
            CASE WHEN l.valuenum > 100 THEN l.valuenum / 1000.0 ELSE l.valuenum END, NULL)) AS wbc_mean_6h,
        AVG(IF(l.itemid IN ({','.join(map(str, lab_ids.get('creatinine', []))) or '-1'}),
            l.valuenum, NULL)) AS creatinine_mean_6h
      FROM grid g LEFT JOIN labs l
        ON l.subject_id = g.subject_id AND l.hadm_id = g.hadm_id
       AND l.charttime > DATETIME_SUB(g.index_time, INTERVAL 6 HOUR)
       AND l.charttime <= g.index_time
      GROUP BY g.subject_id, g.hadm_id, g.stay_id, g.index_time
    ), urine_agg AS (
      SELECT g.subject_id, g.stay_id, g.index_time, COALESCE(SUM(u.urine_ml), 0) AS urine_output_6h
      FROM grid g LEFT JOIN urine u
        ON u.stay_id = g.stay_id
       AND u.charttime > DATETIME_SUB(g.index_time, INTERVAL 6 HOUR)
       AND u.charttime <= g.index_time
      GROUP BY g.subject_id, g.stay_id, g.index_time
    )
    SELECT g.subject_id, g.hadm_id, g.stay_id, g.gender, g.anchor_age, g.intime,
      g.index_time, c.hr_mean_6h, c.map_mean_6h, c.spo2_mean_6h, c.temp_max_6h,
      c.rr_mean_6h, l.lactate_max_6h, l.wbc_mean_6h, l.creatinine_mean_6h,
      u.urine_output_6h
    FROM grid g
    LEFT JOIN chart_agg c USING (subject_id, stay_id, index_time)
    LEFT JOIN lab_agg l USING (subject_id, hadm_id, stay_id, index_time)
    LEFT JOIN urine_agg u USING (subject_id, stay_id, index_time)
    """

# ---------------------------------------------------------------------------
# 标签生成（2026-11-18 修正）
#
# 原实现按旧任务卡的排除规则 `t >= onset - 6h` 剔除窗口，但阳性样本恰好是
# t ∈ [onset-6h, onset)，两者完全重叠 → 全部阳性被删光，label 恒为 0。
# 该冲突由 ChatGPT 在读任务卡时发现并诚实标记，念安裁决修正为下方口径。
# 抽成纯函数是为了能在没有真实 MIMIC 数据时用 mock 数据验证核心逻辑。
# ---------------------------------------------------------------------------
PREDICTION_HORIZON = pd.Timedelta(hours=6)


def assign_labels(events: pd.DataFrame, label_source: str) -> pd.DataFrame:
    """
    按预测任务定义生成标签并执行排除规则（纯函数，可单测）。

    预测任务口径：
      - 索引时刻 t：入 ICU 后的整点网格（6/12/18…小时）
      - 观察窗口 [t-6h, t]：特征只用过去信息，严禁未来泄漏
      - 预测窗口 (t, t+6h]：onset 落在其中 → 阳性（label=1）
      - 排除：入 ICU 时已确诊（onset <= intime）；t >= onset（已发病才预警没意义）

    返回：带 sepsis_label 列的 DataFrame（已剔除不合格窗口，已重置索引）。
    """
    events = events.copy()
    if label_source == "placeholder":
        # 占位标签非临床用途，全 0 且由 label_source 明确标记
        events[LABEL] = 0
        return events.reset_index(drop=True)

    # 2026-11-20（P1-05 边界修复）：onset 查询结果为空时，build_dataset 用 pd.NaT
    # 建列（naive datetime64），而 intime/index_time 是 tz-aware UTC —— 二者直接比较
    # 会抛 "Invalid comparison between datetime64 and DatetimeArray"。统一到 intime 的时区。
    itz = events["intime"].dt.tz
    if itz is not None and events["onset_time"].dt.tz is None:
        events["onset_time"] = events["onset_time"].dt.tz_localize(itz)

    # 1) 排除入 ICU 时已确诊的 stay
    onset = events["onset_time"]
    septic_at_admit = onset.notna() & (onset <= events["intime"])
    events = events.loc[~septic_at_admit].copy()
    onset, t = events["onset_time"], events["index_time"]

    # 2) 排除索引时刻已发病的窗口（t >= onset）
    after_onset = onset.notna() & (t >= onset)
    events = events.loc[~after_onset].copy()
    onset, t = events["onset_time"], events["index_time"]

    # 3) 阳性 = onset ∈ (t, t+6h]  ⟺  t ∈ [onset-6h, onset)
    #    阴性 = onset > t+6h（发病太远）或 onset 为空（全程未发病）
    positive = onset.notna() & (onset > t) & (onset <= t + PREDICTION_HORIZON)
    events[LABEL] = positive.astype("int8")
    return events.reset_index(drop=True)


def _dry_run_all(client, settings: Settings) -> dict:
    """全流程 dry-run：逐条估算 SQL 扫描量，不执行查询、不生成数据。

    2026-11-19 新增（ChatGPT 静态审查 P0-02）：原先 Settings.dry_run 是个
    从未被读取的摆设。现在 dry_run=True 时由本函数接管，逐条干跑所有会被
    执行的 SQL（字典表 / stay / 标签 / 事件），逐条报告估算并守住 max_bytes。
    事件查询用候选 ID 全集估算，是保守上界，不会低估费用。
    """
    from google.cloud import bigquery

    chart_all = ",".join(str(x) for xs in CHART_CANDIDATES.values() for x in xs)
    lab_all = ",".join(str(x) for xs in LAB_CANDIDATES.values() for x in xs)
    derived_sql, fallback_sql = _onset_query(settings)
    sqls = {
        "d_items": (
            f"SELECT itemid, label, category, unitname, linksto "
            f"FROM `{settings.dataset_icu}.d_items` "
            f"WHERE itemid IN UNNEST([{chart_all}])"
        ),
        "d_labitems": (
            f"SELECT itemid, label, fluid, category "
            f"FROM `{settings.dataset_hosp}.d_labitems` "
            f"WHERE itemid IN UNNEST([{lab_all}])"
        ),
        "stays": _stays_query(settings),
        "sepsis3": derived_sql,
        "sofa_fallback": fallback_sql,
        "events": _event_query(
            settings,
            {k: list(v) for k, v in CHART_CANDIDATES.items()},
            {k: list(v) for k, v in LAB_CANDIDATES.items()},
        ),
    }
    results = {}
    for name, sql in sqls.items():
        cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False,
                                      use_legacy_sql=False)
        est = client.query(sql, job_config=cfg).total_bytes_processed or 0
        gib = est / 1024**3
        results[name] = round(gib, 3)
        LOG.info("dry-run %-14s: %.2f GiB", name, gib)
        if est > settings.max_bytes_billed:
            raise RuntimeError(
                f"{name} 预估扫描 {gib:.1f} GiB，超过限制 "
                f"{settings.max_bytes_billed / 1024**3:.1f} GiB；已中止，未执行。"
            )
    return results


def build_dataset(settings: Settings) -> pd.DataFrame:
    _, client = _bq_client(settings.project_id)
    if settings.dry_run:
        # dry-run 模式：只估算、不生成数据；返回空表，由 main 早退跳过写盘。
        _dry_run_all(client, settings)
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    chart_ids, lab_ids, chart_dict, lab_dict = _discover_itemids(client, settings)
    stays = _run_query(client, _stays_query(settings), max_bytes=settings.max_bytes_billed)
    if stays.empty:
        raise RuntimeError("筛选时间范围内没有 ICU stay。")
    derived_sql, fallback_sql = _onset_query(settings)
    onset = pd.DataFrame(columns=["stay_id", "onset_time"])
    label_source = "placeholder"
    if _table_exists(client, f"{settings.derived_dataset}.sepsis3"):
        try:
            onset = _run_query(client, derived_sql, max_bytes=settings.max_bytes_billed)
            # ChatGPT P1-05（2026-11-20）：查询"成功"但返回空表 ≠ 标签可用。
            # 不能静默当成 sepsis3 标签产出全阴性——那会伪装成"真实数据里没有阳性"。
            if onset.empty:
                LOG.warning(
                    "sepsis3 查询成功但返回 0 行：可能是该时间窗真无阳性、数据覆盖不全，"
                    "或派生标签生成异常。不视为有效标签来源，继续尝试 fallback。"
                )
                onset = pd.DataFrame(columns=["stay_id", "onset_time"])
            else:
                label_source = "mimiciv_derived.sepsis3"
        except Exception as exc:
            LOG.warning("sepsis3 查询失败，尝试 fallback：%s", type(exc).__name__)
    if label_source == "placeholder" and _table_exists(client, f"{settings.derived_dataset}.sofa") \
       and _table_exists(client, f"{settings.derived_dataset}.suspicion_of_infection"):
        try:
            onset = _run_query(client, fallback_sql, max_bytes=settings.max_bytes_billed)
            if onset.empty:
                LOG.warning(
                    "fallback（SOFA+suspicion_of_infection）查询成功但返回 0 行："
                    "可能是真无阳性或数据异常，不视为有效标签来源。"
                )
                onset = pd.DataFrame(columns=["stay_id", "onset_time"])
            else:
                label_source = "SOFA+suspicion_of_infection_fallback"
        except Exception as exc:
            LOG.warning("fallback 标签不可用：%s", type(exc).__name__)
    if label_source == "placeholder" and not settings.allow_placeholder:
        raise RuntimeError(
            "Sepsis-3 标签不可用（表不存在 / 查询为空 / 查询失败），且已禁止占位标签。"
            "请检查所选数据集版本、时间范围与 derived 表覆盖；"
            "若确认该时间窗确实无阳性，应显式缩小诊断范围而非用全 0 占位标签。"
        )

    events = _run_query(
        client, _event_query(settings, chart_ids, lab_ids),
        max_bytes=settings.max_bytes_billed
    )
    if events.empty:
        raise RuntimeError("未生成任何时间窗样本。请检查日期范围、itemid 白名单和 Demo 数据覆盖。")

    events["index_time"] = pd.to_datetime(events["index_time"], utc=True)
    events["intime"] = pd.to_datetime(events["intime"], utc=True)
    if not onset.empty:
        onset["onset_time"] = pd.to_datetime(onset["onset_time"], utc=True)
        # 2026-11-19 修复（ChatGPT P1-09）：显式断言 stay_id 在 onset 表中唯一，
        # 防止意外的重复 onset 把窗口样本静默放大。
        events = events.merge(onset[["stay_id", "onset_time"]], on="stay_id",
                              how="left", validate="many_to_one")
    else:
        events["onset_time"] = pd.NaT

    # Age and gender are static. MIMIC anchor_age=91 is top-coded; retain 91 as documented.
    events["age"] = pd.to_numeric(events["anchor_age"], errors="coerce")
    events["gender"] = events["gender"].map({"F": 0, "M": 1})

    # 标签生成：调用可单测的纯函数（2026-11-18 修正了原全阴性 bug）
    events = assign_labels(events, label_source)

    for col in FEATURE_NAMES:
        if col not in events:
            events[col] = pd.NA
    events["urine_output_6h"] = events["urine_output_6h"].fillna(0)
    events["label_source"] = label_source
    result = events[OUTPUT_COLUMNS].copy()  # 2026-11-19：统一走输出契约常量（ChatGPT P2-05）
    result[SUBJECT] = result[SUBJECT].astype("int64")
    result[LABEL] = result[LABEL].astype("int8")
    result = result.sort_values([SUBJECT, "stay_id", "index_time"]).reset_index(drop=True)
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description="Build 6-hour MIMIC-IV ICU samples.")
    parser.add_argument("--project-id", default=os.getenv("GOOGLE_CLOUD_PROJECT"))
    parser.add_argument("--dataset-hosp", default="physionet-data.mimiciv_v3_1_hosp")
    parser.add_argument("--dataset-icu", default="physionet-data.mimiciv_v3_1_icu")
    parser.add_argument("--derived-dataset", default="physionet-data.mimiciv_derived")
    parser.add_argument("--start-date", default="2008-01-01")
    parser.add_argument("--end-date", default="2024-12-31")
    parser.add_argument("--output", default="data/processed/mimic_samples.parquet")
    parser.add_argument("--max-gib", type=float, default=100.0)
    parser.add_argument("--no-placeholder", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="只干跑估算全部 SQL 的扫描量，不执行查询、不生成数据文件")
    args = parser.parse_args()
    if not args.project_id:
        parser.error("请提供 --project-id 或设置 GOOGLE_CLOUD_PROJECT")
    settings = Settings(
        project_id=args.project_id,
        dataset_hosp=args.dataset_hosp,
        dataset_icu=args.dataset_icu,
        derived_dataset=args.derived_dataset,
        start_date=args.start_date,
        end_date=args.end_date,
        output=args.output,
        max_bytes_billed=int(args.max_gib * 1024**3),
        allow_placeholder=not args.no_placeholder,
        dry_run=args.dry_run,
    )
    df = build_dataset(settings)
    if settings.dry_run:
        LOG.info("[OK] dry-run 完成：全部 SQL 估算通过，未执行查询、未写数据文件。")
        return
    out = Path(settings.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    LOG.info("完成：%d rows；输出列数=%d；标签来源=%s", len(df), len(df.columns), df["label_source"].iloc[0])
    LOG.info("患者级切分请使用 subject_id；不要按行随机切分。")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
