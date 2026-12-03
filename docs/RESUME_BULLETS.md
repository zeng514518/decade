# 简历成品 bullet（投递即用 · 中英双语）

> 生成：2026-12-01（连续推进工作块六 · 顺延第 4 项）｜ 用途：把 `PROJECT_BLUEPRINT.md` §九「简历话术（不要说 X，要说 Y）」的 5 条**占位模板填成可直接粘贴的成品**。
> 口径基准：[`VERSION_TALKING_POINTS.md`](VERSION_TALKING_POINTS.md)（§二·补2 标准 headline / §五红线）、[`PORTFOLIO_ASSETS.md`](PORTFOLIO_ASSETS.md) §一。
> **数字源**：`models/artifacts/*/eval/eval_summary.json`、`cross_center_v2.json`。全部为**聚合指标、不含任何逐行真实患者数据**，可安全外发。
> ⚠️ **诚实红线**：本项目是 **6h 预警窗口的严格设定**（标签前移 6h），**没有实测"平均提前 X 小时"的 lead-time 指标**——简历里绝不写"提前 X 小时预警"这类未测数字，只写"6h 预警设定 / onset 前 6h 窗口"。

---

## 0. 项目名与一句话定位

- **中文项目名**：MedGuard-ICU｜ICU 脓毒症早期预警与 FHIR 临床接口原型
- **英文项目名**：MedGuard-ICU — Early Sepsis Risk Prediction with an FHIR R4 Clinical Interface
- **一句话（中）**：不是"又一个分类器"，而是把脓毒症风险预测接进临床工作流的**最后一公里**——数据 → LightGBM → FHIR R4 → SHAP 解释 → 界面，让算法输出成为临床系统可消费、可审计、可解释的标准资源。
- **One-liner (EN)**: An end-to-end ICU early-warning prototype that turns a model score into a **consumable FHIR R4 `RiskAssessment`** — data → LightGBM → FHIR → SHAP → UI, not just a bare probability.

**技术栈行（可直接贴）**：`Python · LightGBM · pandas/numpy · scikit-learn · SHAP · FastAPI/Pydantic · FHIR R4 · Streamlit · pytest (90 passed) · PhysioNet/CinC Challenge 2019`

---

## 1. 中文简历 bullet（按需挑 3–5 条，★ 为必带口径）

1. ★ **建模与评估**：基于 PhysioNet/CinC **Challenge 2019 公开数据（40,336 例 ICU stay，严格 Sepsis-3 标签）**，构建 **6h 预警窗口**的脓毒症早期预警模型；用**患者级切分（70/15/15，SEED=42）**做无泄漏评估，忠实基线 **AUROC 0.714 / AUPRC 0.1408**（**本地切分、非官方榜单**），并给出带 bootstrap 95% CI、可靠性曲线与阈值临床约束反推的完整评估链。
2. ★ **特征工程增强**：诊断出"乳酸/WBC 其实测过、只是没落在 6h 窗内"后，做**历史回填 + 窗内最大值**的 70 特征增强版（阶段 2），同切分同测试集把 **AUROC 提升到 0.8593 / AUPRC 0.4234**；v1/v2 双版本并列、各自标明身份，不挑高混报。
3. ★ **类别不平衡与可信度**：针对真实 ICU **5.61% 低患病率**，以 **AUPRC 为主指标**（随机基线 0.0561）、阈值由 `sensitivity≥0.80` 反推，配合假阳性临床复盘与「测试集只评估一次」的落盘索引，避免离线指标虚高。
4. ★ **可解释性**：为每次预警用 **SHAP** 输出可追溯临床依据（如乳酸上升、血压下降），并做到「**解释—依据—接口三者同源**」——界面归因、FHIR `basis`、`rationale` 来自同一份因子。
5. ★ **临床互操作**：将模型输出映射为 **FHIR R4 `RiskAssessment`** 标准资源（患者、索引时刻 `occurrenceDateTime`、校准概率、`prediction.outcome`、`whenPeriod` 6h 风险窗、`basis` 依据、`mitigation` 建议），实现语义级临床工作流对接，而非仅返回 JSON。
6. **外部验证与自我纠错**：做官方 A/B 两来源**留一中心验证**（**非主评估、已剔除主测试集 5866 例**）得 AUROC **0.7697 / 0.7588**，诚实报告本地 0.859 的乐观偏倚；并从原始记录逐例重算「距上次测量小时数」做消融，**主动推翻了自己第一版结论**，定性回填特征含护理强度代理（t 前合法信息、非标签泄漏、跨中心需警惕）。
7. **工程与复现**：全链路一键复现（默认安全 / `--fresh` / `--real` 三档）、三套数据集产物隔离、`90 passed` 回归测试（含零未来信息泄漏硬证明、v2 `null=未测→NaN` train/serve 契约、FHIR R4 字段合法性）。

> ⚠️ 使用规则：**第 1 条（v1 0.714 主口径）＋ 第 2 条（v2 0.8593 增强版）必须成对出现**，不能只贴 0.8593 一个数；跨中心 0.7697/0.7588 **只能以"外部验证/泛化旁证"身份出现**，绝不写成"换医院也有 0.86"。

---

## 2. English resume bullets (pick 3–5; ★ = mandatory framing)

1. ★ Built a **6-hour early-warning** model for ICU sepsis on the public **PhysioNet/CinC Challenge 2019** dataset (40,336 ICU stays, strict Sepsis-3 labels), evaluated with **patient-level splitting (70/15/15, SEED=42)** and a leakage-free pipeline; faithful baseline **AUROC 0.714 / AUPRC 0.1408** (*local split, not the official leaderboard*), with bootstrap 95% CIs, reliability curves and clinically-constrained thresholding.
2. ★ Engineered a 70-feature enhanced version (history carry-forward + window maxima) on the **same split / same test set**, lifting **AUROC to 0.8593 / AUPRC 0.4234**; reported v1/v2 side by side with explicit version identities instead of cherry-picking the higher number.
3. ★ Handled **5.61% prevalence** class imbalance by prioritizing **AUPRC** (random baseline 0.0561), deriving the threshold from `sensitivity ≥ 0.80`, and enforcing "**test set evaluated once**" via persisted split indices plus false-positive clinical review.
4. ★ Provided per-alert **SHAP** explanations with "**explanation–evidence–interface consistency**": the UI attribution, FHIR `basis` and `rationale` all stem from the same top factors.
5. ★ Mapped model output to a **FHIR R4 `RiskAssessment`** resource (subject, `occurrenceDateTime`, calibrated probability, `prediction.outcome`, 6h `whenPeriod`, `basis`, `mitigation`) for semantic-level clinical workflow integration.
6. Ran **leave-one-source-out external validation** on the official A/B sources (AUROC **0.7697 / 0.7588**, *diagnostic, not the primary evaluation, main test set of 5,866 excluded*), honestly reporting the optimism of the local 0.859; and **overturned my own initial ablation conclusion** by recomputing per-measurement time gaps, characterizing carry-forward features partly as a care-intensity proxy (legitimate pre-t information, not label leakage, caution for cross-center transfer).
7. Full-stack reproducibility (safe / `--fresh` / `--real` modes), three isolated artifact sets, and **88 passing tests** (zero-future-leakage proof, v2 `null→NaN` train/serve contract, FHIR R4 field validity).

> ⚠️ Same rule: **bullet 1 (v1 0.714 primary) + bullet 2 (v2 0.8593 enhanced) must appear together**; cross-center 0.7697/0.7588 only ever as external-validation / generalization context, never as "0.86 generalizes to other hospitals".

---

## 3. 五条 X/Y 话术对照（蓝图 §九填实版）

| # | ❌ 不要说 X | ✅ 要说 Y（成品，可直接引用） |
|---|---|---|
| 1 | "LightGBM 二分类 AUC 0.85" | "在 40,336 例 Challenge 2019 真实数据上，以**严格 6h 预警窗口**构建脓毒症早期预警模型；患者级切分下忠实基线 AUROC 0.714，特征工程增强版 0.8593（均本地切分、非榜单），两版并列、不挑高报。" |
| 2 | "处理了类别不平衡" | "针对 **5.61% 低患病率**设计无泄漏**患者级时序验证**与 AUPRC 主指标评估（随机基线 0.0561），阈值由 sensitivity≥0.80 反推、测试集只评估一次，并做假阳性临床复盘，确保离线指标可解释、不虚高。" |
| 3 | "用了 SHAP" | "为每次预警提供可追溯临床依据（乳酸上升、血压下降），且与 FHIR `basis`/`rationale` 同源，做到解释—依据—接口一致，让医生理解并信任模型输出。" |
| 4 | "做了 FHIR 接口返回 JSON" | "将模型输出映射为 **FHIR R4 `RiskAssessment`** 标准资源，携带患者、索引时刻、校准概率、6h 风险窗与临床依据，实现语义级临床工作流对接（occurrence[x] 用 R4 合法 `occurrenceDateTime`）。" |
| 5 | "用了随机种子写了 README" | "全链路可复现（三档一键脚本 + 落盘测试索引 + `90 passed` 回归测试），并完成假阳性复盘、留一中心外部验证与测量偏倚的自我纠错，保证结果可信、边界诚实。" |

---

## 4. STAR 展开（面试深挖备用，30 秒讲一条）

- **S / T**：ICU 脓毒症每小时延误治疗病死率上升；临床不缺"高 AUC 模型"，缺的是能接进工作流、可审计、可解释的输出。目标＝做一条**数据→模型→FHIR→SHAP→界面**的完整闭环原型。
- **A**：Challenge 2019 真实数据 + 严格 6h 窗口 + 患者级切分防泄漏；LightGBM 双版本（11→70 特征）；SHAP 归因与 FHIR `basis` 同源；FastAPI 4 endpoint + Streamlit；跨中心留一中心诊断剔除主测试集。
- **R**：v1 0.714 / 0.1408（主口径）、v2 0.8593 / 0.4234（增强版，本地切分非榜单）、跨中心 0.7697 / 0.7588（非主评估）、`90 passed`。
- **诚实边界（务必主动讲）**：非医疗器械；所有数字本地切分、非榜单；跨中心 gap≈0.095 说明存在中心间漂移，不说"证明不过拟合"；回填含护理强度代理、跨中心需警惕；AUPRC 崩塌是判别力下降传导、非患病率效应。

---

## 5. 红线自检（投递前逐条打勾，全部满足才可外发）

- [ ] v1 **0.714 / 0.1408** 作为**对外主口径**出现，未被 0.8593 抹掉或替换。
- [ ] v2 **0.8593 / 0.4234** 必带「阶段 2 增强版 / 本地切分 / 非榜单」限定词。
- [ ] 跨中心 **0.7697 / 0.7588** 必带「官方 A/B 两来源留一中心验证 / 独立诊断 / 非主评估 / 已剔除主测试集 5866 例」，且**只作泛化旁证**。
- [ ] 合成版 **0.8678 不出现**在结果/简历里（仅可在"管线验证"语境提及、不作成绩）。
- [ ] **不出现**：「证明不过拟合」「漂移 0.0207」「换医院也有 0.86」「回填主要是真实生理信号/非捷径」「提前 X 小时预警」（未测）「臆写 A/B 对应哪家医院」。
- [ ] fill 归因用 11-30 反向裁决口径：**护理强度代理、t 前合法信息、非标签泄漏、跨中心需警惕**（见 `ABLATION_MEASUREMENT_BIAS.md` §6）。
- [ ] S-B5 补充诊断 0.7794 / 0.7691 **只作口径差异对照，不作对外性能数字**。
- [ ] 全文**不含逐行真实患者数据**，仅聚合指标；`DEMO-P001` 为合成演示 ID。
- [ ] 附「非医疗器械、不可用于临床决策」免责声明。

---

## 6. 与其他文档的关系

| 用途 | 去哪拿 |
|---|---|
| 简历 / 自述 / 项目描述（本文） | `RESUME_BULLETS.md` |
| 面试 15 分钟讲述稿 | `INTERVIEW_TALK.md` |
| 一句话总纲 / 高频追问标准答法 / 禁用表述 | `VERSION_TALKING_POINTS.md` |
| 主结果速览与投递前核对顺序 | `PORTFOLIO_ASSETS.md` |
| 逐份交付物"是什么、能不能外发" | `DELIVERY_MANIFEST.md` |
| 陌生人 5 分钟跑通 | `QUICKSTART.md`、`REPRODUCIBILITY.md` |

> 本文为纯对外表述成品：**零代码、零产物、主结果四数字零改动、测试集 5866 例未重评、历史快照不追改**。
> 若 `DECISIONS.md` / `eval_summary.json` 的数字未来变化，须**同步更新本文 §1/§2/§3/§5 的所有当前陈述**（历史快照例外）。
