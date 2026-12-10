# ICU 脓毒症早期预警系统 · 工程规范与避坑报告

> 工程规范官产出。面向"初学者最容易做错、面试官最容易追问"的点。所有建议按"可直接落地"标准写，涉及争议处给出明确立场。
> 注：FHIR 字段已按统筹裁决统一为 R4（见 PROJECT_BLUEPRINT.md）。

---

## 0. 贯穿全项目的总原则

**一句话：先定预测任务（在哪个时刻、用过去多久、预测未来多久、预测什么标签），再写代码。** 90% 的"看起来很高但不可信"的 AUC，根源都是这一步没定清楚，而不是模型不够复杂。

对面试官要反复传递一个信号：**你做的不是"跑通一个模型"，而是"把算法接进临床工作流且经得起推敲"**。

---

## 1. 数据泄漏（Data Leakage）专题

### 1.1 ICU 时序预测中典型的泄漏方式

| 泄漏类型 | 具体表现（你的项目里最可能踩的） | 为什么是泄漏 |
|---|---|---|
| **患者级泄漏** | 对整个数据集随机 `train_test_split`，同一患者的多次入 ICU 记录、甚至同一次住院的相邻小时样本同时落在训练集和测试集 | 模型"见过这个病人"，测试指标虚高；临床上是拿到新病人，不是见到老病人 |
| **未来信息泄漏** | 用预测时刻 `t` 之后的生命体征（如未来 6h 的心率、血压）做特征；或特征用了"整个住院期间的最小值/最大值" | 真实预测时这些值还不存在，相当于偷看答案 |
| **标签泄漏 / 诊断码泄漏** | 把出院后才录入的 ICD 诊断码、出院医嘱当作特征；或用"最终确诊脓毒症"的整段病程信息构造特征 | 出院诊断是回顾性标注，预测时刻拿不到 |
| **标签定义不严谨** | 用 Sepsis-3 的 SOFA 升高定义标签时，把"确诊时刻的 SOFA"算进特征，或把已经在脓毒症状态的样本也放进预测队列 | 标签本身由 SOFA 定义，再拿同刻/未来 SOFA 当特征 = 自证 |
| **预处理泄漏** | 先在全量数据上做缺失值填充、标准化、特征选择、SMOTE，再切分 | 测试集的分布信息渗入了训练过程 |
| **选择偏倚** | 只保留"住院满 X 小时"或"未早期死亡"的病人 | early death/早出院病人往往是最危重、最难预测的，剔除会让结果偏乐观 |

**最隐蔽的一条**：Sepsis-3 里"可疑感染"通常靠"抗生素医嘱 + 培养采样"锚定，而这两者本身就是治疗行为。如果你把"已用抗生素"当特征，可能间接泄漏了医生的判断（医生疑似感染才给药），这在面试中属于加分项谈资——说明你懂**诊疗行为本身会污染特征**。

### 1.2 正确设计三要素：index time / prediction window / observation window

```
observation window           prediction window
[========|==========]--------[====================]
t-24h    t(索引时刻)  gap(可选)  t+lead ... t+predict_horizon
  只用这段数据做特征          标签：这段内是否发生脓毒症
```

- **index time `t`（索引时刻）**：发出预测的那个时间点。通常按小时网格在入 ICU 后第 4/6/12 小时起放置。
- **observation window（观察窗口）**：`[t - W_obs, t]`，例如过去 24h。**只能用这段时间内的信息**做特征。
- **prediction window（预测窗口）**：`(t, t + W_pred]`，例如未来 12h。标签 = 该窗口内是否发生脓毒症 onset。
- **gap（可选间隔）**：观察结束到预测开始之间留 1h 空白，避免模型靠"此刻极微小的异常"抢答，也更贴近"要留出干预时间"的临床现实。
- **排除规则**：只对"当前尚未脓毒症、且处于感染风险中"的时刻打标签；已经确诊或确诊前 `W_pred` 内的索引时刻要剔除。

### 1.3 可操作实现规则（必须逐条遵守）

1. **切分单位 = 患者（`subject_id`）或至少就诊（`hadm_id`），不是样本行**。同一患者的所有索引时刻必须同属 train / val / test。
2. **再补一个时间外部验证**：按年份划分（如 MIMIC-IV 早期年份训练、晚期年份测试），检验模型是否只是记住了历史诊疗习惯。
3. **所有聚合特征都是"截止到 t 的滑动窗口"**：均值、斜率、方差、最小值、最近值，窗口右端点永远是 `t`。
4. **预处理只在训练集 fit**：`StandardScaler` / `SimpleImputer` / 特征选择 / 编码，全部 pipeline 化，`fit` 只在 train 上。
5. **标签来源可审计**：脓毒症 onset 的推导 SQL 单独成文件，写清 Sepsis-3 判定逻辑与锚点（抗生素+培养、SOFA≥2）。

### 1.4 伪代码

```python
# 1) 先推导标签：每个住院的 sepsis_onset_time（Sepsis-3），记为 t0
cohort = []
for hadm in admissions:
    t0 = derive_sepsis_onset(hadm)          # 无脓毒症则为 None

    # 2) 在该住院内按小时网格放置 index time
    for t in hourly_grid(hadm, start=icu_in + 6h, end=icu_out - 1h):
        if t0 is not None and t >= t0 - W_pred:
            continue                         # 太晚了，不算"提前预警"
        if is_septic_at(hadm, t):
            continue                         # 当前已脓毒症

        # 3) 特征只用观察窗口 [t - W_obs, t]，绝不越过 t
        X = aggregate_window(hadm, start=t - W_obs, end=t)
        # 禁止：future = aggregate_window(hadm, t, t + W_pred)

        # 4) 标签 = 未来预测窗口内是否 onset
        y = 1 if (t0 is not None and t < t0 <= t + W_pred) else 0
        cohort.append({"subject_id": hadm.subject_id, "t": t, "X": X, "y": y})

# 5) 切分：按患者分组，禁止同患者跨集合
train, val, test = group_split(cohort, groups="subject_id", stratify_by="y")

# 6) 预处理只在 train 上 fit
preproc = Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())])
preproc.fit(train.X)
```

---

## 2. 类别不平衡处理

脓毒症阳性率通常 1%–5%，这是本项目最容易被追问的点。

### 2.1 可选策略对比

| 策略 | 优点 | 缺点 | 对 ICU 时序的适配性 |
|---|---|---|---|
| **class_weight / scale_pos_weight** | 不改数据分布，实现简单，LightGBM 一行参数 | 概率会被"扭曲"（不再是真实风险），必须校准；权重过大则过拟合少数类 | 好，但需配合校准 |
| **下采样多数类** | 训练快，平衡直观 | 大量丢弃信息；若随机下采样会破坏时间结构，且同样使概率失真 | 一般，且必须在训练折内做 |
| **SMOTE** | 合成少数类，缓解极端不平衡 | **会造出生理上不合理的生命体征组合**（如心率 40 与乳酸 8 被插值出中间值）；切分前用会泄漏；对时序聚合特征意义存疑；进一步破坏校准 | 本项目不推荐（见立场） |
| **阈值移动（threshold moving）** | 保留模型原始概率的可解释性，直接对齐临床成本/预警时间；不改训练 | 需要单独的验证集来选阈值；阈值选不好会报警泛滥 | **最推荐作为主策略** |

### 2.2 明确立场

- **SMOTE：不推荐用于本项目。** 理由有三：① 你的特征是"有临床含义的生理量"，SMOTE 的线性插值会生成不存在的生命体征组合，临床医生一眼看穿；② 你做的是时序预测，样本点之间有时间依赖，简单 KNN 插值忽略结构；③ 它和校准目标冲突，而临床预警恰恰需要真实概率。**除非你在论文复现场景下明确需要对比，否则不要放进主流程。**
- **首选组合**：**不重采样（或仅轻度 `scale_pos_weight`，如取负正比的平方根而非全量）→ 保留原生概率 → 在独立校准集上做概率校准 → 在验证集上按临床目标选阈值**。阈值移动是主手段，class_weight 是可选辅助。

### 2.3 阈值怎么选（不要拍脑袋用 0.5）

```python
for thr in np.arange(0.05, 0.90, 0.01):
    y_pred = (p_val >= thr)
    lead_times = compute_lead_time(y_pred, onset_times)
    sens_at_6h = mean(lead_times >= 6)
    alerts_per_day = y_pred.sum() / total_patient_days
    ppv = precision_score(y_val, y_pred)

# 选择：满足 alerts_per_day <= 临床可接受上限时，sens_at_6h 最大的 thr
best_thr = argmax(sens_at_6h subject to alerts_per_day <= BUDGET)
```
面试话术：*"阈值不是从 0.5 调出来的，而是从'医生每天能处理几条报警'和'至少要提前 6 小时'两个临床约束反推出来的。"*

---

## 3. 评估规范

### 3.1 AUROC vs AUPRC：为什么两个都要报

- **AUROC** 衡量随机正样本排在随机负样本前面的概率，对**患病率不敏感**。在 1% 阳性率下，AUROC=0.85 听起来不错，但可能"精确率很低、报警一大堆假阳性"。
- **AUPRC（PR-AUC）** 的**随机基线 = 阳性率本身**（如 0.02），对少数类表现敏感，直接反映"报警里面有多少是真的"。
- **结论**：低患病率场景 **AUPRC 比 AUROC 更能反映临床可用性**。两个都报，并明确写出基线（AUC=0.5，AUPRC=患病率≈0.0X）。

### 3.2 校准与 Brier score：临床预警为什么必须有

- 临床医生要的是"这个病人 30% 概率发展成脓毒症"这句话**字面上成立**。树模型（尤其 boosting）常给出过度自信/欠自信的概率。
- **校准评估**：可靠性图（reliability diagram）、Brier score（`mean((p - y)^2)`）、校准截距/斜率（理想为 0/1）。
- **校准方法**：样本量有限时优先 **Platt scaling（sigmoid）**，数据充足再考虑 isotonic。校准必须在**独立校准集**上做。
- 报告话术：*"模型不仅区分得好（AUROC/AUPRC），而且概率可信（Brier / calibration slope），医生才能据此做风险分层和成本-收益决策。"*

### 3.3 提前预警时间（lead time）定义

- 定义：`lead_time = sepsis_onset_time − alert_time`。
- **"有效预警"判定**：模型在 `onset` 之前发出报警，且 `lead_time ∈ [min_lead, max_lead]`，例如 `[4h, 24h]`。`min_lead` 取临床可干预的最小提前量，`max_lead` 防止过早报警。
- 报告方式：**敏感度@lead≥6h**、**假报警数 / 患者日**、**时间到事件曲线**。
- 关键纪律：**onset 之后的报警绝不能算真阳性**，否则指标假高。

### 3.4 亚组分析（体现临床严谨性）

按以下维度分层报告 AUROC / AUPRC / 校准 / 敏感度@lead：年龄（<65 / ≥65）、性别、种族（公平性检查）、ICU 类型（内科/外科/心脏）、合并症（Charlson 指数）。

面试时说"我做了亚组分析并发现 X 组性能偏低，所以在特征/阈值上做了 Y 处理"，是强烈的严谨性信号。

---

## 4. 可解释性与临床可信度

### 4.1 SHAP：全局 + 局部怎么讲

- **TreeExplainer**（LightGBM/XGBoost 用这个，快且精确）。
- **全局解释**（summary / beeswarm + 特征重要性柱状图）：回答"模型整体在看什么"。话术：*"模型主要依赖乳酸、平均动脉压、心率变异性等，这与脓毒症病理生理一致，说明模型学到的是临床信号而非数据噪声。"*
- **局部解释**（单个病人的 waterfall plot）：回答"为什么这个病人此刻被判高危"。话术：*"这位患者风险 0.83，主要因为过去 6h 乳酸从 1.2 升到 3.1、MAP 持续低于 65，与医生判断一致。"* **把 SHAP 值翻译成临床语言**，不要给医生看 "SHAP value = 0.17"。
- 加分项：把局部 SHAP 的 top 特征作为 FHIR `basis` 引用的依据，让"解释—依据—接口"三者一致。

### 4.2 假阳性分析（False Positive Review）——面试高频

为什么必做：阳性率低，即使特异性 95%，大量报警仍是假阳性 → **报警疲劳（alarm fatigue）**，医生会关掉系统，项目就失败了。

怎么做（写成一页表）：
1. 取阈值下所有 FP 样本，随机抽样 30–50 例；
2. 逐例回看病历，分类原因：**标签漏标** / **合理混淆**（术后、创伤、药物）/ **数据质量**（测量误差、导管事件）；
3. 给出结论与改进。

面试话术：*"我没有只看 AUC，而是回头逐例审查了假阳性，发现其中一部分是标签定义的局限，这让我对'离线指标能否转化为临床价值'有了清醒认识。"*

---

## 5. 可复现性规范

- **随机种子**：统一常量 `SEED=42`，设置到 `random.seed` / `np.random.seed` / `train_test_split(random_state=)` / LightGBM 的 `seed`、`feature_fraction_seed`、`bagging_seed`，开启确定性选项并固定线程数。
- **环境锁定**：`requirements.txt` **精确到版本**（`lightgbm==4.3.0` 这种，不要写 `>=`），记录 Python 版本。
- **数据版本记录**：写明 MIMIC-IV 版本、获取日期、提取 cohort 的 SQL 脚本、队列构建流程、数据文件哈希值。README 写清"如何合法获取数据 + 本项目不分发原始数据"。
- **README 必写项**：项目目标与临床背景；数据来源与版本/获取方式；目录结构；**"仅用于研究/作品集演示，不可用于临床决策"**声明；一键复现命令；队列定义与标签推导逻辑；核心结果表；局限性与未来工作。

---

## 6. FHIR 映射规范（RiskAssessment）

> 注：FHIR 中字段是 `subject`（不是法语 `sujet`）。以下基于 FHIR R4；R4 字段名 `effectiveDateTime`，非 R5 的 `occurrenceDateTime`。完整最终版示例见 PROJECT_BLUEPRINT.md。

```json
{
  "resourceType": "RiskAssessment",
  "status": "final",
  "method": { "text": "LightGBM binary classifier v1.0" },
  "code": {
    "coding": [{
      "system": "http://snomed.info/sct",
      "code": "91302008",
      "display": "Sepsis (disorder)"
    }],
    "text": "Risk of sepsis within 12 hours"
  },
  "subject": { "reference": "Patient/123456" },
  "effectiveDateTime": "2024-03-01T08:00:00Z",
  "performer": { "reference": "Practitioner/ICU-AI" },
  "basis": [
    { "reference": "Observation/hr-t-1" },
    { "reference": "Observation/lactate-t-1" },
    { "reference": "Observation/map-t-1" }
  ],
  "prediction": [{
    "qualitativeRisk": { "coding": [{ "system": "http://terminology.hl7.org/CodeSystem/risk-probability", "code": "high", "display": "high" }] },
    "probabilityDecimal": 0.83,
    "whenPeriod": { "start": "2024-03-01T08:00:00Z", "end": "2024-03-01T20:00:00Z" },
    "naturalLanguage": "Patient at high risk of sepsis; consider sepsis bundle."
  }],
  "mitigation": { "text": "Initiate sepsis bundle evaluation" }
}
```

### 如何避免"只是套了个 JSON 壳子"

1. `code.coding` 用标准术语（SNOMED CT / LOINC），不是随便写 `"sepsis"`——临床系统靠 code 做互操作。
2. `basis` 真引用产生该风险的 Observation（乳酸、心率、MAP），并让这些**恰好是 SHAP top 特征**——实现"解释—依据—接口"三者一致。
3. `effectiveDateTime` = 索引时刻 t，不是模型跑批的时间。
4. `whenPeriod` 写清预测窗口，否则 0.83 没有时间含义，临床无法用。
5. `probabilityDecimal` 必须是**校准后的真实概率**。
6. `mitigation` 给出可执行建议，体现"最后一公里"落地。

面试一句话：*"我没有把 FHIR 当成 JSON 格式转换，而是用它表达'哪个病人、在什么时刻、基于哪些临床观测、有多大概率、在多长时间内发生什么、建议怎么做'——这是语义级的临床工作流对接。"*

---

## 7. 学生常见坑 Top 10

| # | 错误做法 | 正确做法 | 面试怎么讲 |
|---|---|---|---|
| 1 | 随机切分样本 | 按 `subject_id` 分组切分 + 时间外部验证 | "我按患者分组并加时间外验证，避免同一病人跨集合导致虚高" |
| 2 | 特征用了 t 之后的生命体征 | 严格 `[t-W_obs, t]` 滑动窗口 | "所有特征右端点锁死在索引时刻，杜绝偷看未来" |
| 3 | 用出院 ICD 码 / 确诊时刻 SOFA 当特征 | 标签推导独立，特征只用 t 之前可得信息 | "我区分了'预测时可得'与'回顾性标注'，避免标签泄漏" |
| 4 | 全量数据上先标准化/填充再切分 | 预处理 pipeline 只在 train 上 fit | "预处理封装进 pipeline，杜绝统计信息泄漏" |
| 5 | 只报 AUROC | AUROC + AUPRC + 基线一起报 | "极低患病率下 AUPRC 更能反映临床报警质量" |
| 6 | 切分前用 SMOTE | 不用 SMOTE；阈值移动为主，必要时轻度 class_weight | "生理指标插值不具临床合理性，我选择保留概率再校准" |
| 7 | 默认阈值 0.5 | 按报警负荷 + 提前时间反推阈值 | "阈值由临床约束决定，而不是拍脑袋" |
| 8 | 未校准就把概率当风险 | 独立校准集 + Platt + Brier/可靠性图 | "临床要的是可信概率，不只是排序能力" |
| 9 | 忽略假阳性与报警疲劳 | FP 逐例回顾 + 报警数/患者日指标 | "我审查了假阳性，发现部分是标签局限，体现落地思维" |
| 10 | 无种子、无版本、README 含糊 | 全链路种子 + 锁定依赖 + 数据版本 + 完整 README | "项目可一键复现，面试官能直接跑通验证" |

---

## 8. 简历话术转换（不要说 X，要说 Y）

1. **模型能力**
   - 不要说：*"我用 LightGBM 做了个二分类，AUC 0.85。"*
   - 要说：*"构建了面向 ICU 的脓毒症早期预警模型，在确诊前平均提前 X 小时发出预警，为抗生素干预争取黄金时间窗。"*

2. **不平衡与评估**
   - 不要说：*"我处理了类别不平衡，调参让 AUC 提高了。"*
   - 要说：*"针对脓毒症仅 X% 的阳性率，设计了无数据泄漏的时序验证与评估体系（AUPRC、校准、预警时间），在报警负荷可控的前提下覆盖 Y% 的真实患者。"*

3. **可解释性**
   - 不要说：*"我用了 SHAP 做可解释性。"*
   - 要说：*"为每次预警提供可追溯的临床依据（如乳酸上升、血压下降），让医生理解并信任模型输出，支撑临床决策而非黑箱。"*

4. **FHIR / 最后一公里**
   - 不要说：*"我做了个 FHIR 接口，返回 JSON。"*
   - 要说：*"将模型输出映射为 FHIR RiskAssessment 标准资源，携带患者、索引时刻、校准概率与临床依据，实现与临床工作流的语义级对接——体现'最后一公里'落地能力。"*

5. **工程严谨性**
   - 不要说：*"项目用了随机种子写了 README。"*
   - 要说：*"全链路可复现（种子、依赖锁定、数据版本、一键脚本）并完成假阳性临床复盘，确保离线指标真正能转化为临床价值。"*

---

### 收尾提醒

面试时最加分的一句话，贯穿始终：**"我关心的不是模型有多准，而是这个预警在临床上能不能被信任、被使用、被复现。"** 把这条主线讲清楚，你的作品集会明显区别于"教程式跑通项目"的候选人。
