# MedGuard-ICU · ICU 脓毒症相关急性生理恶化早期预警原型

> 研究原型 / 作品集演示，**非医疗器械，不可用于任何临床决策**。
> 预测目标为 Sepsis-3 surrogate（急性生理恶化风险），不含感染信号，非严格临床 Sepsis-3 onset。

**一句话定位**：不做"又一个分类器"，而是把风险预测**接进临床工作流的最后一公里**——
数据 → 模型 → FHIR R4 → SHAP 解释 → 可演示界面，让算法输出成为临床系统能消费的标准资源，而非一个裸概率。

---

## 1. 结果速览（先看数字）

三套数字**各归各位，不挑高混报**：

| 版本 | AUROC | AUPRC | 身份与对外口径 |
|---|---:|---:|---|
| **v1** | **0.714** | 0.1408 | 阶段 1 忠实基线，11 特征、严格 6h 单点预警。**对外主口径** |
| **v2** | **0.8593** | 0.4234 | 阶段 2 增强版，70 特征 + 历史回填。必须标注"本地切分 / 非榜单" |
| 跨中心 | 0.7697 / 0.7588 | 0.190 / 0.204 | 留一中心诊断（A→B / B→A），已剔除主测试集，**非主评估** |

- 数据集：PhysioNet/CinC **Challenge 2019** 公开数据（40,336 例，Sepsis-3，6h 预警窗口）。
- 评估：本地患者级切分（70/15/15，SEED=42），**非官方隐藏测试集、非榜单成绩**。
- 患病率 0.0561；AUPRC 随机基线 = 0.0561，v1 是 2.5×、v2 是 7.5×。
- 决策阈值由验证集反推（约束 sensitivity≥0.80 下最大 precision），v1 0.0383 / v2 0.0378。
- 测试基线：**90 passed**。

> 合成版 AUROC 0.8678 仅用于验证管线通，**无临床意义、不写进简历结果**。

---

## 2. 闭环架构

```
原始 psv / 合成数据
    │  6h 观察窗特征、患者级切分、零未来信息回填
    ▼
LightGBM（train → model.txt + feature_list.json + threshold.json）
    │  严格按 feature_list 顺序重排输入列
    ▼
predict.py ──┬──► FastAPI /predict          （概率 + 告警分级 + SHAP Top 因子）
             ├──► FastAPI /fhir/RiskAssessment（FHIR R4 标准资源）
             └──► Streamlit 界面             （仪表盘 + 报文预览）
                      ▲
                      └── SHAP top_factors == FHIR basis.display（解释—依据—接口同源）
```

- **接口层**：FastAPI + Pydantic，`/health`、`/model/info`、`/predict`、`/fhir/RiskAssessment`。
- **互操作**：FHIR R4 `RiskAssessment`，合法 `occurrenceDateTime`、`prediction.outcome`、
  `basis` 引用 SHAP 依据；未测化验（null）映射为 NaN 交给 LightGBM 原生处理。
- **可解释性**：SHAP TreeExplainer（raw 空间），Top 因子同时用于界面展示与 FHIR basis。

---

# MedGuard-ICU · ICU 脓毒症相关急性生理恶化早期预警原型

> 研究原型 / 作品集演示，**非医疗器械，不可用于任何临床决策**。
> 预测目标为 Sepsis-3 surrogate（急性生理恶化风险），不含感染信号，非严格临床 Sepsis-3 onset。

**一句话定位**：不做"又一个分类器"，而是把风险预测**接进临床工作流的最后一公里**——
数据 → 模型 → FHIR R4 → SHAP 解释 → 可演示界面，让算法输出成为临床系统能消费的标准资源，而非一个裸概率。

---

## 1. 结果速览（先看数字）

三套数字**各归各位，不挑高混报**：

| 版本 | AUROC | AUPRC | 身份与对外口径 |
|---|---:|---:|---|
| **v1** | **0.714** | 0.1408 | 阶段 1 忠实基线，11 特征、严格 6h 单点预警。**对外主口径** |
| **v2** | **0.8593** | 0.4234 | 阶段 2 增强版，70 特征 + 历史回填。必须标注"本地切分 / 非榜单" |
| 跨中心 | 0.7697 / 0.7588 | 0.190 / 0.204 | 留一中心诊断（A→B / B→A），已剔除主测试集，**非主评估** |

- 数据集：PhysioNet/CinC **Challenge 2019** 公开数据（40,336 例，Sepsis-3，6h 预警窗口）。
- 评估：本地患者级切分（70/15/15，SEED=42），**非官方隐藏测试集、非榜单成绩**。
- 患病率 0.0561；AUPRC 随机基线 = 0.0561，v1 是 2.5×、v2 是 7.5×。
- 决策阈值由验证集反推（约束 sensitivity≥0.80 下最大 precision），v1 0.0383 / v2 0.0378。
- 测试基线：**90 passed**。

> 合成版 AUROC 0.8678 仅用于验证管线通，**无临床意义、不写进简历结果**。

---

## 2. 闭环架构

```
原始 psv / 合成数据
    │  6h 观察窗特征、患者级切分、零未来信息回填
    ▼
LightGBM（train → model.txt + feature_list.json + threshold.json）
    │  严格按 feature_list 顺序重排输入列
    ▼
predict.py ──┬──► FastAPI /predict          （概率 + 告警分级 + SHAP Top 因子）
             ├──► FastAPI /fhir/RiskAssessment（FHIR R4 标准资源）
             └──► Streamlit 界面             （仪表盘 + 报文预览）
                      ▲
                      └── SHAP top_factors == FHIR basis.display（解释—依据—接口同源）
```

- **接口层**：FastAPI + Pydantic，`/health`、`/model/info`、`/predict`、`/fhir/RiskAssessment`。
- **互操作**：FHIR R4 `RiskAssessment`，合法 `occurrenceDateTime`、`prediction.outcome`、
  `basis` 引用 SHAP 依据；未测化验（null）映射为 NaN 交给 LightGBM 原生处理。
- **可解释性**：SHAP TreeExplainer（raw 空间），Top 因子同时用于界面展示与 FHIR basis。

---

> 🌐 **在线演示**：https://medguard-web.app.workbuddy.host/?sharecode=GJP2CCR676 （纯网页版，无需本地环境；滑块交互 + SHAP 解释 + FHIR 报文）



## 3. 快速启动

完整步骤见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。

```bash
cd "MedGuard-ICU"
.venv/Scripts/python.exe -m pytest -q                 # 90 passed
bash scripts/reproduce_all.sh                          # 合成版全链路（安全，不覆盖产物）
uvicorn src.api.app:app --reload                       # API，文档 /docs
streamlit run src/demo/streamlit_app.py                # 演示界面
```

---

## 4. 目录结构

```
config.py                    数据集开关（synthetic / challenge2019 / challenge2019_v2）、特征定义
src/data/                    make_synthetic / features / load_challenge2019(_v2) / load_mimic
src/models/                  train / evaluate / predict / explain（SHAP）
src/api/                     app（FastAPI）/ fhir（R4 RiskAssessment）
src/demo/                    streamlit_app（界面）
scripts/                     reproduce_all / download_challenge2019 / cross_center_v2 / smoke_* ...
tests/                       90 passed 回归测试（含零未来信息泄漏硬证明）
data/                        challenge2019 / challenge2019_v2 / synthetic（原始与处理后）
models/artifacts/            合成版 / challenge2019 / challenge2019_v2 三套隔离产物
reports/figures/             三套图表
docs/                        DECISIONS / CARD 评审卡 / 技术报告 / 讲述稿 / QA_AUDIT ...
```

**三套产物完全隔离**（合成版在 artifacts 根、v1 在 `challenge2019/`、v2 在 `challenge2019_v2/`），互不覆盖。
真实数据 Switch：`MEDGUARD_DATASET=challenge2019_v2`。

---

## 5. 工程纪律（为什么可信）

- **零未来信息泄漏**：观察窗 `[t-6,t)` 严格在标签前移点之前，回填只用 t 之前历史末值；
  Age/Gender 收紧到 t 之前 + 断言恒定；4 条 v2 测试含"未来值 999 绝不进回填"硬证明。
  CARD-10 独立评审判定**无泄漏**。
- **测试集只评估一次**：切分索引落盘复用；跨中心诊断已剔除主测试集 5866 例（零重叠硬断言）。
- **CARD-10 独立评审闭环**：两条红线裁决（无泄漏 / 跨中心原话不能照写）落 `DECISIONS.md` §17.7。
- **双检查机制**：每次报完成前**每日小检** + **全维度体检固定每周五**（硬性规则，本周 12-04 周五、
  下次 12-11、再下次 12-18），账本 `docs/QA_AUDIT.md`；具体检查日与报告编号以账本当前章节为准。
  数字口径"历史快照不追改、当前状态必须同步"。
- **隐私**：真实患者数据从未发往云端 AI；评审只发代码规格与聚合指标。

---

## 6. 限制与未来工作

- 本地切分评估，官方隐藏测试集（第三家医院）无权限；不得暗示榜单成绩。
- A/B 为两个不同来源（官方未披露具体机构），跨中心 gap ≈0.095 说明存在中心间漂移；
  不外推"任意新医院都如此"。
- v2 的 `*_fill` 对从未测过该指标的患者仍是 NaN（LightGBM 原生容忍）。"距上次测量多久"是强信号：
  11-30 从 psv 严格重算 gap 后消融（验证集）显示，纯 gap 探针 AUROC 0.8553 > fill36 0.8003，
  加入 gap 后 fill gain 占比 0.742→0.395 腰斩——`*_fill` 相当一部分是护理强度代理。
  这是 t 前的合法信息、非标签泄漏，但跨中心外推需警惕（见 [消融报告 §6](ABLATION_MEASUREMENT_BIAS.md)）。
- 未做逐小时全序列 + 时序模型（Transformer/LSTM）；当前单点预警 + 70 特征已进论文区间。
- S4：FHIR `basis` 仍用合规 `Reference.identifier` 占位（Challenge 2019 无真实 FHIR Observation 资源），不臆造 id。
- PhysioNet 认证为背景任务、不设截止；MIMIC-IV 认证到位后作为增强项接入。

---

*详细技术细节见 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)；面试讲述见 [INTERVIEW_TALK.md](INTERVIEW_TALK.md)；口径基准见 [VERSION_TALKING_POINTS.md](VERSION_TALKING_POINTS.md)。*

## 3. 快速启动

完整步骤见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。

```bash
cd "MedGuard-ICU"
.venv/Scripts/python.exe -m pytest -q                 # 90 passed
bash scripts/reproduce_all.sh                          # 合成版全链路（安全，不覆盖产物）
uvicorn src.api.app:app --reload                       # API，文档 /docs
streamlit run src/demo/streamlit_app.py                # 演示界面
```

---

## 4. 目录结构

```
config.py                    数据集开关（synthetic / challenge2019 / challenge2019_v2）、特征定义
src/data/                    make_synthetic / features / load_challenge2019(_v2) / load_mimic
src/models/                  train / evaluate / predict / explain（SHAP）
src/api/                     app（FastAPI）/ fhir（R4 RiskAssessment）
src/demo/                    streamlit_app（界面）
scripts/                     reproduce_all / download_challenge2019 / cross_center_v2 / smoke_* ...
tests/                       90 passed 回归测试（含零未来信息泄漏硬证明）
data/                        challenge2019 / challenge2019_v2 / synthetic（原始与处理后）
models/artifacts/            合成版 / challenge2019 / challenge2019_v2 三套隔离产物
reports/figures/             三套图表
docs/                        DECISIONS / CARD 评审卡 / 技术报告 / 讲述稿 / QA_AUDIT ...
```

**三套产物完全隔离**（合成版在 artifacts 根、v1 在 `challenge2019/`、v2 在 `challenge2019_v2/`），互不覆盖。
真实数据 Switch：`MEDGUARD_DATASET=challenge2019_v2`。

---

## 5. 工程纪律（为什么可信）

- **零未来信息泄漏**：观察窗 `[t-6,t)` 严格在标签前移点之前，回填只用 t 之前历史末值；
  Age/Gender 收紧到 t 之前 + 断言恒定；4 条 v2 测试含"未来值 999 绝不进回填"硬证明。
  CARD-10 独立评审判定**无泄漏**。
- **测试集只评估一次**：切分索引落盘复用；跨中心诊断已剔除主测试集 5866 例（零重叠硬断言）。
- **CARD-10 独立评审闭环**：两条红线裁决（无泄漏 / 跨中心原话不能照写）落 `DECISIONS.md` §17.7。
- **双检查机制**：每次报完成前**每日小检** + **全维度体检固定每周五**（硬性规则，本周 12-04 周五、
  下次 12-11、再下次 12-18），账本 `docs/QA_AUDIT.md`；具体检查日与报告编号以账本当前章节为准。
  数字口径"历史快照不追改、当前状态必须同步"。
- **隐私**：真实患者数据从未发往云端 AI；评审只发代码规格与聚合指标。

---

## 6. 限制与未来工作

- 本地切分评估，官方隐藏测试集（第三家医院）无权限；不得暗示榜单成绩。
- A/B 为两个不同来源（官方未披露具体机构），跨中心 gap ≈0.095 说明存在中心间漂移；
  不外推"任意新医院都如此"。
- v2 的 `*_fill` 对从未测过该指标的患者仍是 NaN（LightGBM 原生容忍）。"距上次测量多久"是强信号：
  11-30 从 psv 严格重算 gap 后消融（验证集）显示，纯 gap 探针 AUROC 0.8553 > fill36 0.8003，
  加入 gap 后 fill gain 占比 0.742→0.395 腰斩——`*_fill` 相当一部分是护理强度代理。
  这是 t 前的合法信息、非标签泄漏，但跨中心外推需警惕（见 [消融报告 §6](ABLATION_MEASUREMENT_BIAS.md)）。
- 未做逐小时全序列 + 时序模型（Transformer/LSTM）；当前单点预警 + 70 特征已进论文区间。
- S4：FHIR `basis` 仍用合规 `Reference.identifier` 占位（Challenge 2019 无真实 FHIR Observation 资源），不臆造 id。
- PhysioNet 认证为背景任务、不设截止；MIMIC-IV 认证到位后作为增强项接入。

---

*详细技术细节见 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)；面试讲述见 [INTERVIEW_TALK.md](INTERVIEW_TALK.md)；口径基准见 [VERSION_TALKING_POINTS.md](VERSION_TALKING_POINTS.md)。*
