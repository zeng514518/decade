# 特征字典（DATA_DICTIONARY）

> **【阶段 0 存档 · 2026-12-01 消歧注，勿按本文理解"当前"】**
> 本文件是 **2026-11-18 阶段 0（合成版 MVP）设计基线**，下方表格与「真实数据阶段 itemid 白名单（待填）」
> 是当时以 **MIMIC-IV** 为真实数据设想写下的**历史记录，保留不追改**（含标题里的"当前 MVP 特征（合成数据）"、
> "从合成数据迁移到 MIMIC 是唯一改动点"等，均为阶段 0 当时口径）。
> **现行真实数据主线已于 2026-11-25 改道 PhysioNet/CinC Challenge 2019**（公开免认证、40,336 例、
> psv 逐小时时序、无 itemid / 无 MIMIC 表概念），MIMIC-IV 降为认证到位后的增强项、不进关键路径。
> **当前特征口径一律以这几处为准**：
> - 权威定义与切换：`config.py`（`FEATURE_NAMES`，v1 = 11 特征 / v2 = 70 特征；`MEDGUARD_DATASET` 三套开关）；
> - 三套数据集与产物路径：`docs/REPRODUCIBILITY.md` §2；
> - 真实数据接入与字段事实：`docs/LOAD_CHALLENGE2019_NOTES.md`；
> - v1/v2 特征构造与统计口径：`docs/TECHNICAL_REPORT.md`（`*_winmax` 窗内最大值 / `*_fill` 历史回填均值）；
> - 主结果与对外口径：`docs/VERSION_TALKING_POINTS.md`、`docs/PORTFOLIO_ASSETS.md` §一。
> 下表"真实 MIMIC 对应 / itemid 白名单"在现行 Challenge 2019 主线下**不适用**，仅作阶段 0 思路留档。

## 阶段 0 当时口径：MVP 特征（合成数据）※历史存档，见上方消歧注

| 特征名 | 含义 | 单位 | 合成数据来源 | 真实 MIMIC 对应 |
|---|---|---|---|---|
| `hr_mean_6h` | 过去 6h 心率均值 | bpm | 合成 | `chartevents` itemid（心率） |
| `map_mean_6h` | 过去 6h 平均动脉压均值 | mmHg | 合成 | `chartevents` 计算自 BP |
| `spo2_mean_6h` | 过去 6h 血氧饱和度均值 | % | 合成 | `chartevents`（SpO₂） |
| `temp_max_6h` | 过去 6h 体温最高 | ℃ | 合成 | `chartevents`（体温） |
| `rr_mean_6h` | 过去 6h 呼吸频率均值 | /min | 合成 | `chartevents`（呼吸频率） |
| `lactate_max_6h` | 过去 6h 乳酸最高 | mmol/L | 合成 | `labevents` 乳酸 itemid |
| `wbc_mean_6h` | 过去 6h 白细胞均值 | 10⁹/L | 合成 | `labevents` WBC |
| `creatinine_mean_6h` | 过去 6h 肌酐均值 | mg/dL | 合成 | `labevents` 肌酐 |
| `urine_output_6h` | 过去 6h 尿量 | mL | 合成 | `outputevents` 尿量 |
| `age` | 年龄 | 岁 | 合成 | `patients.anchor_age` |
| `gender` | 性别 | 0/1 | 合成 | `patients.gender` |
| `sepsis_label` | 标签：未来 6h 内是否 onset | 0/1 | 潜在线性模型生成 | `mimiciv_derived.sepsis3` |
| `subject_id` | 患者标识（切分单位） | — | 合成 | `patients.subject_id` |

## 真实数据阶段的 itemid 白名单（待填）

从字典表按 label 模糊匹配得到 itemid 后填入下表。**这是从合成数据迁移到 MIMIC 的唯一改动点。**

| 变量 | MIMIC 表 | itemid 列表 | 备注 |
|---|---|---|---|
| 心率 | chartevents | 待查 `d_items` label LIKE '%Heart Rate%' | 注意剔除异常单位 |
| MAP | chartevents | 待查 | 或从侵入/无创血压计算 |
| 乳酸 | labevents | 待查 `d_labitems` | SOFA/脓毒症核心 |
| 血培养 | microbiologyevents | — | Sepsis-3 疑似感染判定 |
| 抗生素 | prescriptions | — | 全身给药，排除 topical |

> 纪律：chartevents 约 3 亿行，务必 `usecols` 只读白名单 itemid + `WHERE itemid IN (...)`，不要读全表。
