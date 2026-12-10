# ICU 脓毒症早期预警系统 — 技术调研报告

> 调研员产出。基于 PhysioNet/MIMIC 官方文档、FHIR R5 规范、HL7 官方与行业资料、以及 PubMed/PMC 同行评议文献。凡有数字、编码范围、表名处均给出具体值与出处；文末列出矛盾点与判断。
> 注：本报告中 FHIR 字段按 R5 撰写，统筹时已统一为 R4（见 PROJECT_BLUEPRINT.md）。

---

## 1. MIMIC-IV 数据集

### 1.1 PhysioNet 获取流程（credentialing）

MIMIC-IV 属于 PhysioNet 的**认证访问（credentialed access）**数据，不是注册即下。完整链路是"账号 → 培训 → 认证 → 签 DUA → 下载/云查询"：

1. **注册 PhysioNet 账号**（physionet.org）。机构邮箱非必需但"有助于通过审核"；可在账号里绑定 ORCID（含机构归属）加速验证。
2. **完成 CITI 培训**。官方指定课程为 **"Data or Specimens Only Research"**，机构必须选 **"Massachusetts Institute of Technology Affiliates"**——即使你不在 MIT，也要选 MIT（这是为访问 MIT 管理的数据而设的入口，且选它课程免费）。提交时上传 **CITI Completion Report（完成报告）**，**不能只上传证书**。
3. **提交 credentialing 申请**（Profile → Settings → Credentialing）。学生/博士后**必须填写导师作为 reference**（"Do not list yourself as reference"），导师会收到 `credentialing@physionet.org` 的确认邮件需要回复——这是最常见的卡点。
4. **等待审核**。官方口径 **1–2 周**（"typically 1-2 weeks"；另一处表述"several business days"）；若 pending 超过一周，让 reference 检查是否漏回确认邮件。**不提供加急**（"we do not offer expedited review"），按收到顺序审。
5. **签署 DUA（Data Use Agreement）**。认证通过后到 MIMIC-IV 项目页 Files 区点签。注意 **MIMIC-IV、MIMIC-IV-Note、MIMIC-IV-ED、MIMIC-IV-ECG、MIMIC-CXR、MIMIC-III 各需单独签 DUA**。
6. **取数**。推荐云访问：Google Cloud **BigQuery**（最省事，直接写 SQL，数据集名 `mimiciv_v3_1_hosp` / `mimiciv_v3_1_icu`）、GCS、AWS；本地下载为 CSV 压缩包（约 8 GB，解压/建库后约 100–130 GB，`chartevents` 单表约 3 亿行），本地需自搭 PostgreSQL。

**注意点**：数据不可与他人共享（含课堂/团队内共享，每人须各自认证）；**LLM 使用受零保留（zero data retention）政策约束**——本地模型不限，云端 API 必须确认零保留，这对你做"FHIR 接口 + 演示界面"很关键（别把 MIMIC 真实数据贴给在线大模型）。真实日期被平移到 **2100–2200**，真实年份只以 `patients.anchor_year_group`（`2008-2010`/`2011-2013`/`2014-2016`/`2017-2019`/`2020-2022`）保留。

来源：
- PhysioNet FAQ：https://www.physionet.org/about/faqs
- MIMIC 官方"How do I get access"：https://mimic.mit.edu/docs/faq/how-to-get-access
- MIMIC 官方 Getting Started：https://mimic.mit.edu/docs/gettingstarted/
- CITI 课程指引：https://physionet.org/about/citi-course/

### 1.2 版本与规模

**MIMIC-IV v3.1**（2024-10 发布）为最新主版本，数据跨度 **2008–2022**（v2.x 为 2008–2019，这是版本差异，见第 6 节）。官方/Brown 大学页面给出的规模：

| 指标 | 数值 |
|---|---:|
| 唯一患者总数 | **364,627** |
| 至少一次住院的患者 | 223,452 |
| 仅急诊（未住院）患者 | 141,175 |
| 住院次数（hosp.admissions） | **546,028** |
| ICU 住院次数（icu.icustays） | **94,458** |
| ICU 唯一患者 | **65,366** |

> 说明：官方 v3.1 页面上的规模统计标注"as of MIMIC-IV v3.0"，v3.1 发布说明只修少量 bug、未改规模，故视为最新有效值。另有第三方预印本写"299k(525k)"，与官方口径冲突，我判断那是把统计口径换成了"特定成人 ICU 队列/不同去重方式"，**以官方 364,627 / 546,028 / 94,458 为准**。

**Demo 版**：`MIMIC-IV Clinical Database Demo 2.2`，**100 名患者、31 张表**，表结构/列名/主键关系与母库**逐字相同**，仅去掉自由文本病历。**免申请开放**，许可 **ODbL 1.0**，解压约 **15.5 MB**（另有资料称约 3 MB 压缩包口径，均无所谓量级），笔记本十分钟可装进 SQLite 跑通。另有 `MIMIC-IV FHIR Demo 2.1.0`（把 v2.2 + ED 转成 FHIR 资源，同样 100 人、ODbL 1.0）——**这个项目做 FHIR 接口时可直接拿它当参照样本**。

来源：
- PhysioNet v3.1 项目页：https://physionet.org/content/mimiciv/3.1/
- Brown CODIAC 数据页：https://docs.bcbi.brown.edu/codiac-for-health/ursa-ri/datasets/mimic-iv
- Demo 页：https://physionet.org/content/mimic-iv-demo/2.2/ ；AWS 开放数据：https://aws.amazon.com/marketplace/pp/prodview-s6lj7celudka2
- FHIR Demo：https://physionet.org/content/mimic-iv-fhir-demo/2.1.0

### 1.3 核心表、主键与关联方式

MIMIC-IV 主数据集分两模块：`hosp`（全院 EHR）与 `icu`（MetaVision ICU 系统）。三级关联键是 **subject_id → hadm_id → stay_id**：

| 表（模块） | 主键 / 粒度 | 关键字段 | 关联方式 |
|---|---|---|---|
| `patients` (hosp) | **subject_id**（一人一行） | gender, anchor_age, anchor_year, anchor_year_group, dod | 顶层 |
| `admissions` (hosp) | **hadm_id**（一次住院一行） | subject_id, admittime, dischtime, admission_type, hospital_expire_flag | subject_id → patients |
| `icustays` (icu) | **stay_id**（一次 ICU 入住一行） | subject_id, hadm_id, intime, outtime, first_careunit, last_careunit, los | hadm_id → admissions |
| `chartevents` (icu) | 无单一主键；事件级（subject_id+hadm_id+stay_id+itemid+charttime） | itemid, charttime, storetime, value, valuenum, valueuom, warning | **itemid → d_items**；stay_id → icustays。约 3 亿行，最大表 |
| `labevents` (hosp) | **labevent_id**（v2.1+ 引入） | subject_id, hadm_id, **specimen_id**, itemid, charttime, storetime, value, valuenum, flag | **itemid → d_labitems** |
| `prescriptions` (hosp) | **prescription_id** | subject_id, hadm_id, drug, startdate, enddate, route, dose_val_rx, formulary_drug_cd | hadm_id → admissions；**Sepsis-3 抗生素识别来源** |
| `diagnoses_icd` (hosp) | (subject_id, hadm_id, **seq_num**) | icd_code, icd_version (9/10) | **icd_code+icd_version → d_icd_diagnoses** |
| `d_icd_diagnoses` (hosp) | (icd_version, icd_code) | long_title | 字典表 |
| `d_items` (icu) | **itemid** | label, category, unitname, param_flag | 字典表（查心率/血压/乳酸等 itemid） |
| `d_labitems` (hosp) | **itemid** | label, category, fluid | 字典表 |
| `microbiologyevents` (hosp) | **microevent_id** | subject_id, hadm_id, charttime, spec_itemid, org_itemid, ab_itemid, interpretation, is_abx_test | **Sepsis-3 疑似感染的"培养"来源** |
| `outputevents` (icu) | 事件级 | itemid, charttime, value（尿量） | SOFA 肾脏分量 / 尿量动力学 |
| `inputevents` (icu) | 事件级 | itemid, starttime, endtime, amount, rate | 血管升压药暴露（泄漏审计要用） |

典型 join 链：
```sql
 patients p
 JOIN admissions  a ON p.subject_id = a.subject_id
 JOIN icustays    i ON a.hadm_id    = i.hadm_id
 JOIN chartevents c ON i.stay_id    = c.stay_id
 JOIN d_items     d ON c.itemid     = d.itemid
```

**给你的实操建议**：先用 `d_items` / `d_labitems` 按 `label` 模糊匹配出 itemid 列表再取数（例如心率、MAP、呼吸频率、体温、SpO₂、乳酸、肌酐、血小板、胆红素、GCS——正好覆盖 SOFA 六项）；`chartevents` 极大，务必按 stay_id + itemid 过滤后再拉。

来源：PhysioNet v3.1 项目页（表清单）https://physionet.org/content/mimiciv/3.1/ ；MIMIC 官网模块说明 https://mimic.mit.edu/ ；实践笔记 https://engineersofai.com/docs/applied-ai/ai-in-healthcare/patient-outcome-prediction

### 1.4 是否可用 Demo 先开发：可以，且应当

**结论：强烈建议用 Demo 起步**。理由：①免认证、当天可跑通，避免认证 1–2 周卡住 1–2 个月的项目节奏；②表结构同构，SQL/ETL/特征工程代码可 1:1 迁移到全库；③FHIR Demo 可同时验证接口层。限制：100 人**没有任何统计结论价值**，只能做管线联调；Sepsis-3 阳性病例极少，不足以训练/评估。推荐路径：**Demo 打通全链路 → 认证并行申请 → 全库替换数据重跑**。

---

## 2. Sepsis-3 脓毒症标签定义

### 2.1 先澄清一个常见混淆（重要）

任务描述把"ICD 编码 + 疑似感染 + SOFA 升高"写成了同一个组合逻辑，这里必须拆开——**这是文献里最常见的口径混用**：

- **Sepsis-3 临床定义（Singer et al., JAMA 2016;315(8):801-810, doi:10.1001/jama.2016.0287）= 疑似感染（suspected infection）+ SOFA 急性升高 ≥ 2 分**，**不含 ICD 编码**。MIMIC-IV 官方 derived 表 `mimiciv_derived.sepsis3` 就是按这个实现的。
- **ICD 编码定义**（Angus / Martin / explicit codes）是** administrative claims 的替代口径**，用于流调与编码研究，不是 Sepsis-3 本身。

2025 年一篇发表在 *J Transl Med* 的读者来信（Wang G, Zhang Y. **"Concerns regarding sepsis identification using ICD codes in MIMIC-IV based research"**, PMCID: PMC12269155）明确批评：单用 ICD-9/10 会错分（漏掉未编码的临床脓毒症、纳入无生理证据者），**建议改用 MIMIC-IV 官方 sepsis3 derived 表或做敏感性分析**。你的项目做"早期预警"，标签必须有时间锚点，因此**必须用 Sepsis-3 结构化口径，ICD 仅作辅助/对照**。

### 2.2 权威复现方法（MIMIC-IV 上）

**两步逻辑**（源自 Seymour CW et al., *JAMA* 2016;315(8):762-774 "Assessment of Clinical Criteria for Sepsis"，MIMIC Code Repository 实现）：

**Step 1 — 疑似感染（suspected infection, SI）**：抗生素给药 **AND** 微生物培养，时间窗满足：
- 培养在抗生素**之前 72 小时内**，或抗生素**之后 24 小时内**（即 culture within 72h before antibiotic OR within 24h after）。
- 抗生素限定静脉/口服等全身给药（**排除外用 topical**）；用 `prescriptions` + `formulary_drug_cd`/`drug` 匹配，`emar` 可补。
- 培养来自 `microbiologyevents`（血、尿、呼吸道等各类标本），**不要求阳性**（Sepsis-3 不要求培养阳性）。
- 多组"抗生素-培养"配对时取**最早**一组，得到 `suspected_infection_time`。

**Step 2 — SOFA ≥ 2**：用**24 小时最差值**计算 SOFA，要求 SI 时间 **前 48 小时到后 24 小时**窗口内 SOFA 相比基线**升高 ≥ 2 分**。SOFA 六分量与 MIMIC 字段：

| 分量 | 主要字段/来源 |
|---|---|
| Respiration | PaO₂/FiO₂（`labevents` 血气 + `chartevents` FiO₂），或 SpO₂/FiO₂ |
| Coagulation | 血小板 `labevents`（itemid 51228 等） |
| Liver | 总胆红素 `labevents` |
| Cardiovascular | MAP + 血管升压药（`inputevents`/`prescriptions`） |
| CNS | GCS（`chartevents`，itemid 45459/723 等） |
| Renal | 肌酐 `labevents` 或尿量 `outputevents` |

**关键假设坑**：官方 derived 表**默认所有患者基线 SOFA = 0**（院前基线通常不可得），因此实际是"SOFA 绝对值 ≥ 2"而非严格的"从基线升高 ≥ 2"。论文里必须写明这一简化。`ricu`（R 包）的 `label_sep3()` 提供 `delta_cummin/delta_start/delta_min` 三种"升高"定义供选择（默认 `delta_cummin`，`sofa_thresh=2L`, `si_lwr=48h`, `si_upr=24h`）——这正是"升高参照点不清"的证据。

**可直接用的现成表**：BigQuery `mimiciv_derived.sepsis3`，字段含 `stay_id, subject_id, antibiotic_time, culture_time, suspected_infection_time, sofa_time, sofa_score, respiration, coagulation, liver, cardiovascular, cns, renal, sepsis3(BOOL)`。sql 片段：
```sql
SELECT s.stay_id, i.subject_id, i.hadm_id,
       s.suspected_infection_time AS sepsis_onset,
       s.sofa_score, a.hospital_expire_flag
FROM mimiciv_derived.sepsis3 s
JOIN mimiciv_icu.icustays i USING (stay_id)
JOIN mimiciv_hosp.admissions a ON i.hadm_id = a.hadm_id
WHERE s.sepsis3 = TRUE;
```

来源：
- MIMIC Code Repository 论文：Johnson AEW et al. *Sci Data* 2018, doi:10.1038/sdata.2018.143
- Sepsis-3 derived 表字段说明：https://skillmd.com/skills/majiayu000/sepsis-3-cohort
- `ricu::sep3` 文档：https://eth-mds.github.io/ricu/reference/label_sep3.html
- 批评信：https://pmc.ncbi.nlm.nih.gov/articles/PMC12269155/

### 2.3 ICD 编码范围（作辅助/对照用）

**Explicit（显式）编码**：
- ICD-9-CM：**995.91**（sepsis）、**995.92**（severe sepsis）、**785.52**（septic shock）；扩展含 **038.x**（septicemia）、**790.7**（bacteremia）。
- ICD-10-CM：**R65.20**（severe sepsis without septic shock）、**R65.21**（with septic shock）、**A40.0–A40.9**（链球菌）、**A41.0–A41.9**（葡萄球菌及其他，**A41.9** = unspecified）。

**Angus 算法**：109 个感染编码 + 13 个器官功能障碍编码（感染 AND 器官衰竭才判为 severe sepsis）；**Martin 算法**：5 个感染编码 + 29 个器官衰竭编码。Rhee et al. *JAMA* 2017;318(13):1241-9 比较了临床口径与 claims 口径的发病率差异。不同算法患病率估计可差 **3.5 倍**——别混用。

SQL 伪代码（ICD 对照队列）：
```sql
SELECT DISTINCT hadm_id FROM diagnoses_icd
WHERE (icd_version = 9  AND icd_code IN ('99591','99592','78552'))
   OR (icd_version = 10 AND (icd_code IN ('R6520','R6521') OR icd_code LIKE 'A41%'));
-- 注意 MIMIC 中 icd_code 无小数点，A41.9 写作 'A419'
```

### 2.4 标签定义中的常见坑

1. **抗生素 vs 培养的先后与窗口**：窗口取反会让大量病例错位；必须用 SI 时间（通常取培养时间）做锚。
2. **抗生素种类**：漏掉静脉给药或误把外用/口服冲洗液算进去；`prescriptions` 里同一通用名有上百种 `formulary_drug_cd`，需建完整映射表。
3. **基线 SOFA = 0 的假设**：疾病本身在入院前已存在时，医院内 SOFA 可能"没升高"而漏标；且人院时已脓毒症的病例，ICU-only 定义**检测不到**。
4. **时间锚点 = 最早 SI 事件**：多组配对时若取最后一次，会把"已治疗"的事件当 onset，破坏 lead time。
5. **标签时间 vs 预测时间**：Sepsis-3 onset 是回顾性确定的；特征必须严格 `< onset - lead_time`，否则标签本身通过"临床已怀疑脓毒症才做的血培养/抗生素"造成**信息泄漏**。
6. **培养阳性不是必须**：要求 `interpretation = positive` 会大幅缩小队列，偏离 Sepsis-3。

---

## 3. 预测模型与评估基线

### 3.1 常用模型与公开性能范围（务必区分任务）

**先区分两个任务**，面试时别混：
- **onset 预测（是否发生脓毒症）**：类别极不平衡（landmark 处发生率约 **0.37%–2.7%**），AUROC 通常落在 **0.75–0.90**，AUPRC 往往只有 **0.1–0.6**。
- **脓毒症患者死亡预测**：阳性比例高得多，AUC 可达 **0.88–0.90**。

具体公开数值：

| 来源 | 任务/设置 | 模型 | 指标 |
|---|---|---|---|
| AllSci/ADBA 2025 *"An Explainable Leakage-Audited Framework for Multi-Horizon Sepsis-3 Onset Forecasting…"*（MIMIC-IV v3.1, 64,363 stays, 6,431 阳性） | 未来 4/6/12/24h onset | **LightGBM** | held-out **AUROC 0.782 / 0.772 / 0.750 / 0.720**；时间外验证 6h AUROC 0.762；top-2% 报警策略覆盖 40.3% 病例，15.5 次报警/100 患者日 |
| Europe PMC 预印本 *"Dynamic Landmark-Based Prediction of Sepsis…"*（MIMIC-IV, 呼吸支持患者, 6h 窗口） | 6h landmark | **Logistic Regression** | **AUROC 0.78**（RF 0.77） |
| Research Square *"Hybrid Explainable AI for Early Sepsis Prediction…"*（6h lead, 阳性率 2.705%） | 6h lead | XGB/LightGBM/CatBoost 集成 | **AUROC 0.9029, AUPRC 0.6053**, Brier 0.0159, 固定敏感度 75% 时 PPV 仅 15.79%, NNE 6.33, 3.29 报警/天 |
| 台大硕士论文（doi:10.6342/NTU202202105） | MIMIC-IV, SIRS 标准 | XGBoost | onset AUROC **0.836**；**提前 8h AUROC 0.902**；CNN 提前 8h 0.917 |
| 王梓阳等《基于机器学习的脓毒症死亡率预测模型对比研究》（中国医学科学院） | 脓毒症 30 天死亡 | **LightGBM** | **AUC 0.900**（准确率 0.808），外部验证 0.883；SAPS II 仅 0.748 |

**给你的基线策略**：Logistic Regression（可解释基线）→ LightGBM（主力，快、支持 SHAP TreeExplainer）→ XGBoost（对照）→ LSTM（时间序列对照，仅在有足够算力和数据时）。**AUROC 不要报到 0.9 以上还宣称"提前预警"**——那多半是泄漏；脚踏实地的 physiology-only 6h onset 模型 AUROC 约 **0.75–0.80**、AUPRC 约 **0.1–0.3**，更有说服力。

来源：
- https://journals.adbascientific.com/chf/article/view/197
- https://europepmc.org/article/PPR/PPR1170308
- https://www.researchsquare.com/article/rs-10309995/latest.pdf
- https://tdr.lib.ntu.edu.tw/handle/123456789/86183

### 3.2 为什么 AUPRC 比 AUROC 更适合类别不平衡

**核心机制**：AUROC 横轴 FPR = FP/(FP+TN)，分母被海量真阴性主导——即使产生大量假警报，FPR 仍接近 0，AUROC 虚高且**对患病率不敏感**；AUPRC 的 Precision = TP/(TP+FP) **完全不含 TN**，少量 FP 就会显著压低 precision，因此直接暴露报警负担。随机分类器的 AUROC 恒为 **0.5**，而 AUPRC 的随机基线等于**阳性患病率**（如 2% 时只有 0.02），是有意义的下界。

权威依据：
- Richmond et al. **"Reporting accuracy of rare event classifiers"**, *npj Digital Medicine* 2018, doi:10.1038/s41746-018-0062-0
- Delphine Maucort-Boulch, *J Clin Epidemiol* 2015 (PMID 25881487)：患病率 1% 时 AUPRC 与 PPV 相关性 ρ=0.995，AUC 仅 0.724

**临床话术**：AUPRC 的每个点直接告诉医生"在这个阈值下，抓到多少比例的真脓毒症（recall）+ 报警里有多少是真的（precision/PPV）"，这正对应**报警疲劳**这一临床落地核心矛盾。务必同时报告 PPV、NPV、每 100 患者日报警数、NNE（Number Needed to Evaluate），并附 Brier score / 校准曲线。

### 3.3 提前预警时间（lead time）如何定义与报告

- **定义**：`lead_time = t_onset − t_prediction`。建模时把标签**前移** h 小时（"predict sepsis within next h hours"），例如 Research Square 那篇把 SepsisLabel 前移 6 小时构造 `Clinical_Target`；多地平线模型则分别训练 4h/6h/12h/24h。
- **报告方式**：报告**中位数（IQR）lead time**（如"中位 4–8 小时"），再报告**按阈值的检出率分解**（如 AllSci 那篇：top-2% 报警策略在 0–6h 内检出 17.8%、0–24h 内 29.3%、总体提前检出 40.3%）。同时给出**误报负担**（报警/100 患者日）和**固定敏感度下的 PPV**（如 75% 敏感度时 PPV 15.8%）。
- **工程含义**：lead time 必须有"可行动性"——预警要早到足以让护士/医生做血培养、乳酸复查、抗生素评估，但太早则 PPV 崩塌。这就是"actionable lead time"的取舍。

### 3.4 时间切分与数据泄漏（面试高频）

**为什么不能随机切分**：EHR 有天然时间顺序，随机切分会让未来信息进入训练（temporal leakage），且低估分布漂移（编码习惯、人群、治疗方案随年份变化）。

**正确切分**（三条同时满足）：
1. **时间切分**：按 `anchor_year_group` 或入院/导管时间排序，前段训练、中段验证、**最后一段测试**（如 train 2008–2016 / val 2017–2019 / test 2020–2022）。AllSci 那篇用"最新去标识年份组"做时间外验证，6h AUROC 0.762（略低于内部 0.772）。
2. **患者级切分**：同一患者的所有 ICU stay/入院必须整体在同一 split，用 `GroupKFold(groups=subject_id)`，避免同一人跨 train/test 被模型"记住"。
3. **特征无未来信息**：为每个预测行记录 `prediction_time`，仅用 `charttime < prediction_time` 的数据；标准化均值/方差只用训练集算；LOCF 填充也要注意不能把 onset 后的值带回来。

**最隐蔽的泄漏**：用"临床怀疑脓毒症后才产生的信号"做特征——**血培养医嘱数、抗生素给药、血管升压药启用、乳酸复查频次**本身是医生怀疑感染的 workflow 信号，不是纯生理。AllSci 那篇专门做了**泄漏审计**：移除血管升压药暴露、测量年龄通道、观察掩码通道后 AUROC 变化 **< 0.01**，据此声明模型靠生理信号而非 workflow 伪影——这是你项目里非常值得复刻的"加分项"。

来源：
- Clinical AI Field Guide：http://book.clinicalai.guide/chapters/01b-framing-ai-ml.html
- EngineersOfAI 临床预测实践笔记：https://engineersofai.com/docs/applied-ai/ai-in-healthcare/patient-outcome-prediction

---

## 4. 可解释性：SHAP 在临床模型中的作用

**是什么**：SHAP（Shapley Additive Explanations）是基于博弈论 Shapley 值的**加性特征归因**方法，对每个样本把模型输出分解为各特征的带符号贡献，满足**局部准确性、一致性、缺失性**三条公理。对 LightGBM/XGBoost 用 **TreeSHAP**（路径依赖、精确、可处理相关特征），比 KernelSHAP 快几个数量级。

**在临床模型里的三重作用**：

1. **全局特征重要性**：蜂群图/条形图给出排名并标注方向。AllSci 那篇在多地平线脓毒症模型中，SHAP 一致识别出**神经状态（GCS）、体温、尿量动力学、肾功能指标、炎症变量、生命体征、乳酸相关动态**为主导预测因子——正好对应 Sepsis-3 病理生理，能证明模型"学对了"。
2. **个体级解释（床旁可讲）**：给出单个患者的 **waterfall plot**，把风险拆成"乳酸↑ +3.2、收缩压↓ +2.1、GCS↓ +1.8 …"，你可以对护士讲"**模型给出了哪些预警信号**"。
3. **信任与验证**：文献报道引入 LIME/SHAP 后医生对系统的信任从 67% 升至 94%（15 名医生，p<0.001）；临床医生可核对模型依据是否与医学知识一致，若无关变量主导则标记复核。

**必须讲清的局限（体现 maturity）**：
- SHAP 是**事后解释**，量化的是模型内的**统计关联，不是因果效应**。不能说"改这个变量就能预防脓毒症"。
- 相关特征之间的归因会在代理变量间转移，**条件 vs 边际估计会改变贡献值**。
- 存在**反馈偏倚/固化效应**：长期输出单一逻辑会导致某类样本消失，模型退化——需多中心前瞻数据 + 部署后持续更新。

来源：
- Nature *Pediatric Research* 2026 (doi:10.1038/s41390-026-05503-5)
- PMC12523390、PMC12753400
- 武汉协和杂志 2025 ECPR 综述：https://www.whuhzzs.com/article/doi/10.13201/j.issn.1009-5918.2025.11.011

---

## 5. FHIR 接口与 HL7 v2

### 5.1 资源选择：RiskAssessment（首选）

FHIR R5 规范（§9.11）原文："Risk assessments are a **specialized type of observation** … Capture of a single risk MAY be done using the Observation class … but **for consistency, all risk assessments and prognosis SHOULD be captured using RiskAssessment**." 它属于工作流中的 **Event 资源**，由 CDSS 工作组负责。

| 资源 | 适合度 | 理由 |
|---|---|---|
| **RiskAssessment** | ✅ **首选** | 原生支持"对某主体的多个可能结局 + 各自概率 + 时间范围 + 评估方法 + 依据资源 + 缓解建议"；`method` 记录模型版本，`basis` 引用送入模型的 Observation，可审计 |
| Observation | ⚠️ 可行但降级 | 规范允许单个风险用 Observation，但丢掉多结局、时间窗、缓解等结构，且语义上"风险"不是"测量值" |
| Flag | ❌ 不合适 | Flag 表达"是否需要注意"的二元标记（如过敏、禁忌），无概率、无时间窗 |
| DetectedIssue | 次要 | 更偏药物相互作用等，不是预测 |

**映射设计**：`subject` → Patient/{mrn}；`encounter` → Encounter/{hadm_id}；`occurrenceDateTime`（R4 用 `effectiveDateTime`）→ 预测时刻；`method` → "MedGuard-ICU LightGBM v1.0 (Sepsis-3, 6h horizon)"；`prediction.outcome` → "Sepsis-3 onset within 6h"（SNOMED 编码）；`prediction.probabilityDecimal` → 0.72；`prediction.whenPeriod` → [t, t+6h]；`qualitativeRisk` → high；`basis` → 送模型的 Observation；`mitigation` → "复查乳酸、血培养，评估抗生素"；`rationale` → SHAP 前三大正贡献。

来源：FHIR R5 RiskAssessment：https://www.hl7.org/fhir/riskassessment.html （R6 快照：https://build.fhir.org/riskassessment.html）

### 5.2 RiskAssessment JSON 响应示例（R5 原文，R4 修正版见 PROJECT_BLUEPRINT.md）

```json
{
  "resourceType": "RiskAssessment",
  "id": "medguard-ra-20261118-001",
  "status": "final",
  "method": { "text": "MedGuard-ICU LightGBM v1.0 (Sepsis-3 label, 6h horizon, physiology-only)" },
  "code": { "coding": [{ "system": "http://medguard.local/fhir/CodeSystem/risk-type", "code": "sepsis-onset-risk", "display": "Sepsis-3 onset risk" }] },
  "subject": { "reference": "Patient/10001234", "display": "De-identified Patient 10001234" },
  "encounter": { "reference": "Encounter/20005678" },
  "occurrenceDateTime": "2115-03-14T09:30:00Z",
  "performer": { "reference": "Device/medguard-engine-1" },
  "basis": [
    { "reference": "Observation/lactate-21150314" },
    { "reference": "Observation/map-21150314" },
    { "reference": "Observation/gcs-21150314" }
  ],
  "prediction": [{
    "outcome": { "coding": [{ "system": "http://snomed.info/sct", "code": "91302008", "display": "Sepsis (disorder)" }], "text": "Sepsis-3 onset within 6 hours" },
    "probabilityDecimal": 0.72,
    "qualitativeRisk": { "coding": [{ "system": "http://terminology.hl7.org/CodeSystem/risk-probability", "code": "high", "display": "high" }] },
    "relativeRisk": 3.4,
    "whenPeriod": { "start": "2115-03-14T09:30:00Z", "end": "2115-03-14T15:30:00Z" },
    "rationale": "Top SHAP drivers: lactate +1.8 mmol/L vs baseline, MAP -12 mmHg, urine output decline; GCS normal lowers risk.",
    "mitigation": "Repeat lactate, obtain blood cultures, reassess antibiotics and hemodynamics."
  }]
}
```

### 5.3 HL7 v2 ADT 消息在临床工作流中的角色

**FHIR 与 HL7 v2 不是替代关系，而是分层协作**：HL7 v2 是医院里跑了几十年、至今仍是主流的**实时事件通知层**，FHIR 是较新的**API/资源表示层**。

- **ADT = Admission/Discharge/Transfer**，被称为"医院的神经系统"：患者每次入院/转科/出院/信息更新，EHR/PAS 就发一条 ADT，经集成引擎（如 Mirth Connect）广播给 LIS、RIS/PACS、药房、计费、床位管理、临床数据仓库等所有下游系统，各系统据此更新自己的工作流并回 ACK。
- **关键事件**：**A01** 入院通知、**A02** 转科（如 ED→ICU）、**A03** 出院、**A04** 登记（门诊/ED）、**A08** 信息更新、**A40** 合并患者 ID；取消类 A11/A12/A13。关键段：MSH、EVN、PID、PV1、OBX、IN1。传输常用 **MLLP over TCP/IP**。
- **对你的项目的意义（讲"最后一公里"的核心素材）**：**ADT 是触发器的角色**——当 A02 消息把患者转入 ICU，你的预警引擎收到该事件后开始订阅该患者生理数据流；引擎产出的风险结果用 **FHIR RiskAssessment** 回写到 EHR/CDS。即 **"ADT 管流程触发 + FHIR 管结果承载"**。

来源：
- HL7 官方 ADT 指南：https://www.hl7.org/implement/standards/product_brief.cfm?product_id=185
- https://www.hl7.org/implement/standards/
- https://hl7-integration.co/post/hl7-adt-messages-explained

---

## 6. 发现的矛盾说法与我的判断

1. **MIMIC-IV 数据年份跨度 2008–2019 vs 2008–2022**：以 v3.1 官方为准 = 2008–2022。
2. **ICU 入院数 94,458 vs 299,712**：采用官方 94,458 / 546,028 住院 / 364,627 患者。
3. **Sepsis-3 是否含 ICD 编码**：Sepsis-3（Singer 2016）**不含 ICD**；ICD 是 administrative 替代口径。项目主标签用 derived `sepsis3` 表，ICD 仅作对照。
4. **SOFA 是"绝对值≥2"还是"较基线升高≥2"**：官方 derived 表假设基线=0（实为绝对值≥2），如实写明这一简化。
5. **性能数字差异巨大（AUROC 0.72 vs 0.99）**：以 0.75–0.80 作为可信提前预警基线；任何 0.95+ 的数字先怀疑泄漏。
6. **Demo 大小"15.5 MB"vs"约 3 MB"**：压缩 vs 解压口径，不影响结论。

---

## 7. 可直接采信的关键结论清单

1. MIMIC-IV v3.1 含 **364,627 患者 / 546,028 住院 / 94,458 次 ICU 入住**，跨度 2008–2022。
2. 获取数据须 PhysioNet credentialing：CITI 培训（MIT Affiliates）+ 导师 reference + 签 DUA，**审核 1–2 周、不加急**。
3. Demo 版（100 人、31 表、15.5 MB、ODbL 1.0、免申请）与母库同构，**应先用它打通全管线，同时并行申请全库认证**。
4. 三级关联键为 **subject_id → hadm_id → stay_id**；核心表 `icustays/chartevents/labevents/prescriptions/diagnoses_icd`，字典表 `d_items/d_labitems/d_icd_diagnoses`。
5. Sepsis-3 = **疑似感染（抗生素 + 培养，培养在抗生素前 72h 或后 24h）+ SOFA 急性升高 ≥2**；有官方 derived 表 `mimiciv_derived.sepsis3`，但其假设基线 SOFA=0。
6. ICD 编码（995.91/995.92/785.52；R65.20/R65.21；A41.x）是 administrative 替代口径而非 Sepsis-3 本身。
7. physiology-only 的 6h 提前预警可信 AUROC 约 **0.75–0.80**（AUPRC 约 0.1–0.3）；AUROC 0.9+ 须先排查数据泄漏。
8. 类别不平衡下 **AUPRC 优于 AUROC**（随机基线=患病率），并应报告 PPV/报警负担/Brier 校准；lead time 用中位数报告并做多 horizon（4/6/12/24h）。
9. 必须**按时间 + 按患者（GroupKFold）+ 严格 `charttime < prediction_time`** 切分与取特征，并做 paired leakage audit。
10. FHIR 首选 **RiskAssessment**；**HL7 v2 ADT 负责触发流程**，SHAP 负责回答"模型给出了哪些预警信号"——三者共同构成完整闭环。

**报告完**。
