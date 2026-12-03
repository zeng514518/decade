# MedGuard-ICU 脓毒症早期预警系统 — 架构设计报告

> 架构师产出。面向初学者、以作品集/面试为目标的务实设计。核心理念：**做完整闭环（数据处理 → 模型 → FHIR 临床接口 → 可演示界面），体现"最后一公里贯通能力"**。不涉及微服务、Docker、K8s、复杂 CI/CD。
> 注：标签定义与 FHIR 版本的最终裁决见 PROJECT_BLUEPRINT.md。

---

## 0. 先说在前面：三个"防卡死"原则

1. **MIMIC-IV 授权可能要等几周**（PhysioNet 需 CITI 培训 + 申请）。所以**第 1 天就用合成数据把流程跑通**，申请并行进行，拿到数据后只替换数据层，其余不动。
2. **临床数据脏且大**：`chartevents` 单表压缩后数 GB。不要试图读全表、不要自动从几千个 itemid 里挑特征。**人工维护一个 20~30 个变量的 itemid 白名单**，只读需要的列。
3. **FHIR 不等于要部署 FHIR 服务器**：作品集里只需返回"符合 FHIR R4 结构"的 JSON（重点是 `RiskAssessment` 资源），不需要 HAPI FHIR。面试时这点反而显得懂取舍。

---

## 1. 系统四层架构

```
                【推理/演示方向：自上而下】
┌──────────────────────────────────────────────────────────────┐
│ 展示层 Presentation  · Streamlit                              │
│ 选患者/录体征 → 风险仪表盘 + 趋势图 + SHAP 解释 + FHIR 报文预览 │
└───────────────▲──────────────────────────────────────────────┘
                │ HTTP JSON  (/predict  /fhir/RiskAssessment)
┌───────────────┴──────────────────────────────────────────────┐
│ 接口层 Interface  · FastAPI + Pydantic + FHIR R4              │
│ /health  /predict  /fhir/RiskAssessment  /model/info          │
│ 职责：输入校验、调用模型、封装 FHIR 资源、附带可解释性、统一错误 │
└───────────────▲──────────────────────────────────────────────┘
                │ 进程内直接调用 predict.py（MVP 不走网络）
┌───────────────┴──────────────────────────────────────────────┐
│ 模型层 Model  · LightGBM + SHAP                               │
│ train / evaluate / explain / predict                          │
│ 产出：model.txt + 阈值 + 指标图 + SHAP 图                       │
└───────────────▲──────────────────────────────────────────────┘
                │ 样本矩阵 X + 标签 y（parquet / pickle）
┌───────────────┴──────────────────────────────────────────────┐
│ 数据层 Data  · MIMIC-IV CSV/SQLite + 合成数据                  │
│ 加载 / 清洗 / 标签 / 6h 滑动窗口特征 / 按患者切分               │
└──────────────────────────────────────────────────────────────┘

                【训练/离线方向：自下而上】
   数据层 → 特征矩阵 → 模型层(训练/评估/解释) → 落盘 artifacts → 被接口层加载
```

**各层职责与数据流向**

| 层 | 核心职责 | 输入 | 输出 | 关键约束 |
|---|---|---|---|---|
| **数据层** | 读 MIMIC 表、定义脓毒症标签、构造 6h 窗口特征、按患者切分 | 原始 CSV/SQLite、合成数据 | `X_train/val/test`、`y_*`、特征清单 | 同患者不得跨训练/测试；itemid 白名单 |
| **模型层** | 训练树模型、调阈值、算指标、生成 SHAP、封装推理 | 特征矩阵 + 标签 | `model.txt`、阈值、指标/图、解释器 | 只在 train 上 fit，val 早停，test 只评估一次 |
| **接口层** | 参数校验、推理编排、FHIR 封装、返回解释 | 特征 JSON / 患者数据 | 风险 JSON + FHIR RiskAssessment | 无状态、模型进程内单例加载 |
| **展示层** | 人机交互、结果可视化、FHIR 报文预览 | 用户输入 / demo 样本 | 图表、告警、报文 | 调用简单、失败可降级为静态截图 |

**两个流向要说清**：训练是**离线**的自下而上（数据→模型→落盘）；推理是**在线**的自上而下（界面→API→模型）。接口层和模型层通过 `predict.py` 在**同一进程内**调用，避免初学者维护两个服务器——这是关键的简化。

---

## 2. 完整目录结构与关键文件作用

基于已建目录 `E:\我的第一个大项目\MedGuard-ICU脓毒症预警\`：

```
MedGuard-ICU脓毒症预警/
├── README.md                      # 项目门面：动机/架构/跑法/结果/局限
├── requirements.txt               # 锁定依赖版本（pip freeze 生成）
├── config.py                      # 全局配置：路径、随机种子、超参、itemid 白名单、阈值
├── .gitignore                     # 忽略 data/raw、models/*.txt、__pycache__ 等
│
├── data/                          # 【不提交 Git】数据存放区
│   ├── raw/                       #   MIMIC-IV 原始 CSV（gitignore）
│   ├── processed/                 #   特征矩阵 parquet、切分索引
│   └── synthetic/                 #   合成数据 CSV（可提交，体积小）
│
├── models/artifacts/              # 【部分提交】训练产物（model.txt 可不提交）
│   ├── model.txt                  #   LightGBM 模型（gitignore）
│   ├── feature_list.json          #   特征顺序（必须提交，推理对齐用）
│   └── threshold.json             #   决策阈值（val 上确定）
│
├── src/                           # 核心源码包
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_mimic.py          # 读 CSV/SQLite，按 stay_id 抽取所需列
│   │   ├── labels.py              # 脓毒症标签（ICD 编码 / Sepsis-3 简化版）
│   │   ├── features.py            # 6h 滑动窗口聚合 → 每"患者-时刻"一行
│   │   ├── split.py               # 按 subject_id 分组切分 70/15/15
│   │   └── make_synthetic.py      # 生成合成数据（MVP 救命脚本）
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py               # LightGBM 训练 + 早停 + 存盘
│   │   ├── evaluate.py            # AUROC/PR-AUC/混淆矩阵/校准 + 画图
│   │   ├── explain.py             # SHAP summary / waterfall
│   │   └── predict.py             # 推理封装：load model → predict → 解释（单例）
│   ├── api/
│   │   ├── __init__.py
│   │   ├── app.py                 # FastAPI 应用，定义 endpoints
│   │   ├── schemas.py             # Pydantic 请求/响应模型（自动校验+文档）
│   │   └── fhir.py                # 构造 FHIR R4 RiskAssessment JSON
│   └── demo/
│       ├── __init__.py
│       └── streamlit_app.py       # Streamlit 界面（调 predict.py）
│
├── notebooks/                     # 探索过程（作品集里展示"思考过程"）
│   ├── 01_eda.ipynb               #   数据分布、标签 prevalence、缺失率
│   ├── 02_features.ipynb          #   窗口特征可视化验证
│   ├── 03_model.ipynb             #   建模迭代（可分阶段跑）
│   └── 04_results.ipynb           #   指标与图汇总
│
├── docs/
│   ├── PROJECT_BLUEPRINT.md       #   统筹决策版（主文档）
│   ├── 01_RESEARCH.md             #   本报告：调研
│   ├── 02_ARCHITECTURE.md         #   本报告：架构
│   ├── 03_ENGINEERING_STANDARDS.md#  工程规范
│   ├── DATA_DICTIONARY.md         #   特征字典（每个特征含义+itemid）
│   └── QUICKSTART.md              #   3 分钟跑通 Demo 的步骤
│
├── reports/figures/               # 提交：供 README 引用的图
│   ├── roc.png  ├── pr.png  ├── confusion_matrix.png
│   ├── shap_summary.png  ├── shap_waterfall.png
│   └── demo_screenshot.png
│
└── tests/
    └── test_smoke.py              # 冒烟测试：合成数据→训练→API 能跑通
```

**关键文件说明（初学者易卡点）**

- `config.py`：用一个文件集中所有"魔法数字"。**用绝对路径会坑你**——统一用 `pathlib.Path(__file__).parent` 拼相对路径，避免 Windows 反斜杠问题。
- `features.py`：整个项目的核心，也是最容易写错的地方。**先在合成数据上验证窗口逻辑正确，再上真实数据。**
- `models/artifacts/feature_list.json`：训练时保存特征**顺序**，推理时必须按同顺序重排，否则预测全错。这是最常见的隐蔽 bug。
- `predict.py` 用 `@lru_cache` 或模块级全局变量加载模型一次，避免每次请求都读盘。

---

## 3. 技术栈选型与理由

| 组件 | 选择 | 理由（对初学者友好） |
|---|---|---|
| **Python** | **3.10**（3.11 亦可） | 3.10 生态最稳，LightGBM/Streamlit/FastAPI 轮子齐全，避坑最多。README 里写死版本。 |
| **数据处理** | **pandas + numpy** | 已掌握，零学习成本。配合 `pyarrow` 读写 parquet（比 CSV 快、体积小）。 |
| **模型** | **LightGBM**（推荐，二选一） | ① **原生支持 NaN**，临床缺失值不用填充/独热，省掉一大堆预处理；② 直方图 + leaf-wise，训练快、内存小，单机构建好上手；③ 与 SHAP `TreeExplainer` 完美配合。*XGBoost 也好，但它对缺失值要显式处理且参数更繁琐，故不选。* |
| **可解释性** | **SHAP** | `TreeExplainer` 对树模型精确且快；summary/waterfall 两张图就是面试加分项。 |
| **API 框架** | **FastAPI** | 基于类型注解自动生成校验和 Swagger 文档（`/docs`），几乎不用写文档，非常适合展示"接口能力"。 |
| **界面** | **Streamlit** | 几十行代码出 Web 界面，无需 HTML/JS，改完即刷新。作品集演示神器。 |
| **包管理** | **venv + pip + requirements.txt**（主推） | 最通用、面试官都认识；`python -m venv .venv` → `pip install -r requirements.txt`。*可选 uv：更快、单工具替代 pip/venv，但团队/面试官未必装，作为可选加速项提及即可。* |
| **配置** | **config.py**（单文件） | 不引入 YAML 解析依赖，改起来直观。 |

> 简化提示：`requirements.txt` 先用 `pip install pandas numpy lightgbm shap fastapi uvicorn streamlit scikit-learn pyarrow`，跑通后 `pip freeze > requirements.txt` 锁定版本即可。

---

## 4. 数据流程设计

### 4.1 端到端流程图

```
[MIMIC-IV 原始表]                     [合成数据源（并行备份）]
 icustays    chartevents                 make_synthetic.py
 labevents   prescriptions      ─┐      生成同结构 CSV
 diagnoses_icd  patients         │             │
        │                         │             │
        └──────────┬──────────────┴─────────────┘
                   ▼  load_mimic.py：只读白名单 itemid，按 stay_id 聚合
          原始事件长表 (stay_id, charttime, itemid, valuenum)
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
  labels.py                features.py
 脓毒症标签 y           6h 滑动窗口特征
 (ICD/Sepsis-3)         mean/min/max/last/std + 缺失掩码
        └──────────┬──────────┘
                   ▼  每个"患者-预测时刻" = 1 行样本  (X, y)
            样本矩阵 X（~28 特征） + 标签 y
                   │
                   ▼  split.py：GroupShuffleSplit(by=subject_id)
        ┌──────────┼──────────┐
     train 70%   val 15%   test 15%     ← 同一患者绝不跨集合
        │           │          │
        │     早停/调阈值   最终评估（只跑一次）
        └──────────┼──────────┘
                   ▼  train.py: LightGBM
              model.txt + threshold.json
                   ▼  evaluate.py / explain.py
         ROC · PR-AUC · 混淆矩阵 · 校准 · SHAP
                   ▼
           predict.py → FastAPI → Streamlit
```

### 4.2 关键设计说明

**① 特征窗口（6 小时滑动窗口）**
- 对每个 ICU 住院 `stay_id`，设定预测时刻 `t`（如入 ICU 后第 6、12、18…小时）。
- 取 `(t-6h, t]` 内的数据，按变量聚合：`mean / min / max / last / std`。
- 变量白名单示例（约 20~30 个）：心率、血压/平均动脉压 MAP、SpO₂、体温、呼吸频率、乳酸、白细胞、肌酐、胆红素、血小板、尿量、年龄、性别、SOFA 分项等。
- **简化**：先固定 `t` 为若干整点、只做 `mean/last` 两种聚合，跑通后再加 `min/max/std`。

**② 标签定义（脓毒症）**
- 研究金标准是 Sepsis-3（疑似感染 + SOFA 急性升高 ≥2），但实现复杂。
- **初学者方案**：用 ICD 编码定义（ICD-9 `99591/99592/78552`，ICD-10 `A41/R65` 等）作为血管脓毒症标签，在 `diagnoses_icd` 中匹配。
- 折中方案：用 `prescriptions` 抗生素 + `labevents` 血培养定义"疑似感染"，再叠加 SOFA。作品集里**明确写出你用了哪种、为什么简化**，比假装完美更得分。
- **⚠️ 统筹裁决见 PROJECT_BLUEPRINT.md：主标签最终采用官方 `mimiciv_derived.sepsis3` 表，ICD 仅作对照。**

**③ 样本切分（防数据泄漏，重中之重）**
- **必须按患者（`subject_id`）切分**，不能按行随机切——否则同一患者的多个窗口同时出现在训练和测试里，指标虚高，面试官一问就露馅。
- 用 `sklearn.model_selection.GroupShuffleSplit(groups=subject_id)`。
- 还有时序维度：MIMIC 日期已脱敏，若想做"时间外验证"可按年份切（如 2019-2020 训练、2021 测试），作为加分项提及即可。
- **验证集用于早停和选阈值；测试集只在最后评估一次**，绝不参与任何调参。

**④ 缺失值**：LightGBM 原生处理 NaN，不要做均值填充（会引入偏差）；可选加一列"该变量在窗口内是否缺失"的掩码特征。

---

## 5. API 设计

### 5.1 Endpoints 清单

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查：服务/模型状态 |
| POST | `/predict` | 输入特征 → 风险概率 + 告警等级 + Top 影响因素 |
| POST | `/fhir/RiskAssessment` | 输出 FHIR R4 `RiskAssessment` 资源 |
| GET | `/model/info` | 模型元信息：类型/版本/特征/指标 |

> 进阶可选 `/predict/batch`（批量预测），非必需。

### 5.2 请求/响应示例

**`GET /health`**
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "v1.0",
  "timestamp": "2026-07-20T09:12:00Z"
}
```

**`POST /predict` — 请求体**
```json
{
  "patient_id": "P00123",
  "timestamp": "2026-07-20T08:30:00",
  "features": {
    "hr_mean_6h": 112.5,
    "map_mean_6h": 68.0,
    "spo2_mean_6h": 93.0,
    "temp_max_6h": 38.9,
    "rr_mean_6h": 24.0,
    "lactate_max_6h": 2.8,
    "wbc_mean_6h": 14.2,
    "creatinine_mean_6h": 1.4,
    "urine_output_6h": 420.0,
    "age": 67,
    "gender": 1
  }
}
```

**`POST /predict` — 响应体**
```json
{
  "patient_id": "P00123",
  "sepsis_risk": 0.87,
  "alert_level": "high",
  "decision_threshold": 0.42,
  "top_factors": [
    {"feature": "lactate_max_6h", "shap_value": 0.21, "direction": "升高风险"},
    {"feature": "map_mean_6h",   "shap_value": -0.12, "direction": "降低风险"},
    {"feature": "hr_mean_6h",    "shap_value": 0.09,  "direction": "升高风险"}
  ],
  "model_version": "v1.0",
  "timestamp": "2026-07-20T09:12:00Z"
}
```
> 注：`alert_level` 阈值（如 <0.3 低、0.3~0.6 中、>0.6 高）和 `decision_threshold` 都应在**验证集**上按目标灵敏度确定，不要拍脑袋用 0.5。

**`POST /fhir/RiskAssessment` — 响应体（FHIR R4，最终版见 PROJECT_BLUEPRINT.md）**
```json
{
  "resourceType": "RiskAssessment",
  "id": "ra-sepsis-P00123",
  "status": "final",
  "method": { "text": "MedGuard-ICU LightGBM 脓毒症预警模型 v1.0" },
  "subject": { "reference": "Patient/P00123" },
  "occurrenceDateTime": "2026-07-20T08:30:00Z",
  "prediction": [{
    "outcome": { "coding": [{ "system": "http://snomed.info/sct", "code": "91302008", "display": "Sepsis (disorder)" }] },
    "probabilityDecimal": 0.87,
    "relativeRisk": 4.3,
    "description": "未来6小时内发生脓毒症的预测概率"
  }],
  "basis": [
    { "reference": "Observation/lactate-P00123" },
    { "reference": "Observation/map-P00123" }
  ]
}
```

### 5.3 FHIR 风格如何体现（面试要点）

- **标准资源类型**：用 `RiskAssessment`（FHIR 里专门表达"风险预测"的资源），而不是自造 JSON。
- **标准字段语义**：`status`、`subject`（Patient 引用）、时间字段、`prediction.outcome/probabilityDecimal`、`basis`。
- **术语编码**：`outcome.coding` 带 `system`（SNOMED CT URL）+ `code` + `display`，体现"临床语义可互操作"。
- **时间用 ISO 8601 + Z**，引用用 `ResourceType/id` 形式。
- **架构诚实声明**：这是"FHIR 风格"输出，未接真实 FHIR 服务器（HAPI），也未接真实 EHR——这是范围取舍，不是缺陷。面试时主动说"下一步可对接 HAPI FHIR 和真实 EHR，并处理 consent/脱敏"。

> 医疗免责声明：所有接口响应/README 注明"本研究原型仅供演示，非医疗器械，不可用于临床决策"。

---

## 6. 分阶段路线图（6 阶段，1~2 个月）

> 每阶段都设计成"即使 MIMIC 没到手也能推进"。

### 阶段 1｜环境搭建 + 问题理解（第 1 周）
- **目标**：跑通 Python 环境，理解脓毒症临床问题与 MIMIC 表结构。
- **任务**：建 venv、装依赖；申请 PhysioNet 凭据（CITI）；跑 `make_synthetic.py` 造数据；写 `01_eda.ipynb`；精读 2~3 篇 Sepsis-3/早期预警综述的摘要。
- **产出物**：可运行的合成数据 CSV；EDA notebook；`docs/DATA_DICTIONARY.md` 初稿。
- **验收标准**：
  - [ ] `python -c "import lightgbm, shap, fastapi, streamlit"` 无报错
  - [ ] `requirements.txt` 已生成且版本锁定
  - [ ] EDA 里能看到标签分布和特征缺失率
  - [ ] MIMIC 申请已提交（异步等待）

### 阶段 2｜数据管道（第 2~3 周）
- **目标**：完成"原始表 → 样本矩阵"的可复用流水线。
- **任务**：写 `load_mimic.py`（先支持合成数据，MIMIC 到了再扩展）、`labels.py`、`features.py`（6h 窗口）、`split.py`（按患者切分）。
- **产出物**：`data/processed/*.parquet`；特征清单；`02_features.ipynb`。
- **验收标准**：
  - [ ] 样本数、特征维度合理，打印出来能看到
  - [ ] 验证 train/val/test 的 `subject_id` 集合**完全不重叠**
  - [ ] 随机抽 3 个样本，人工核对窗口聚合值正确
  - [ ] MIMIC 数据到位后，同一套代码能产出同结构矩阵

### 阶段 3｜建模与评估（第 3~4 周）
- **目标**：训练出一个有像样指标的 LightGBM 模型。
- **任务**：`train.py`（早停）、`evaluate.py`（AUROC、PR-AUC、混淆矩阵、校准曲线）、在验证集上定阈值；notebook 记录调参过程。
- **产出物**：`model.txt`、`threshold.json`、指标表、`reports/figures/roc.png|pr.png|confusion_matrix.png`。
- **验收标准**：
  - [ ] 测试集 AUROC 与 PR-AUC 已计算并记录（PR-AUC 更重要）
  - [ ] 阈值是在验证集上定的，测试集只评估一次
  - [ ] 三张图已生成并能解释
  - [ ] 对比了一个基线（如逻辑回归 or "全预测阴性"），说明模型确实有效

### 阶段 4｜可解释性 + 模型封装（第 4~5 周）
- **目标**：让模型"可解释、可复用"。
- **任务**：`explain.py` 生成 SHAP summary/waterfall；`predict.py` 封装单例加载 + 推理 + Top 因子。
- **产出物**：`shap_summary.png`、`shap_waterfall.png`；稳定的 `predict(df)` 接口。
- **验收标准**：
  - [ ] 能说出"模型最看重的 3 个特征"及其临床合理性
  - [ ] 单样本 waterfall 图能展示"为什么这个患者被判高风险"
  - [ ] `predict()` 输入特征顺序由 `feature_list.json` 保证，不会被列顺序坑
  - [ ] SHAP 太慢时已采样

### 阶段 5｜接口层 FastAPI + FHIR（第 5~6 周）
- **目标**：把模型包装成标准临床接口。
- **任务**：`schemas.py`（Pydantic）、`app.py`（4 个 endpoints）、`fhir.py`（RiskAssessment 构造）。
- **产出物**：可运行的 API；`/docs` 自动文档；FHIR JSON 示例。
- **验收标准**：
  - [ ] `uvicorn src.api.app:app --reload` 启动成功，`/docs` 可交互
  - [ ] 4 个 endpoint 都能返回预期 JSON
  - [ ] `/fhir/RiskAssessment` 输出符合 FHIR R4 结构
  - [ ] 非法输入（缺字段）能得到 422 校验错误

### 阶段 6｜展示层 + 作品集打磨（第 6~8 周）
- **目标**：一个能演示、能讲清楚的最终作品。
- **任务**：`streamlit_app.py`（仪表盘+趋势+SHAP+FHIR 预览）；补全 README、QUICKSTART、架构图；截图；整理面试讲述稿；`test_smoke.py`。
- **产出物**：完整 GitHub 仓库；Demo 截图/GIF；15 分钟讲述大纲。
- **验收标准**：
  - [ ] 陌生人按 README 能在 5 分钟内跑起 Demo
  - [ ] README 含指标表、截图、架构图、限制与未来工作
  - [ ] 能对着仓库完整讲 15 分钟
  - [ ] `pytest tests/test_smoke.py` 通过

**常见卡点 → 简化方案**
- **MIMIC 还没到**：全程用 `make_synthetic.py`，流程完全一致，拿到数据只换数据层。
- **chartevents 太大读不动**：只 `usecols` 白名单 itemid；用 SQLite + `WHERE itemid IN (...)` 加索引；或先抽 500 个 stay 做原型。
- **SHAP 很慢**：`TreeExplainer` 背景数据采样 100~500 条，summary 图用测试集子集。
- **Streamlit 要不要真调 API**：MVP 让 Streamlit **直接 import `predict.py`**（同进程），不必起两个服务；想演示"HTTP 闭环"时再改成 `requests.post('/predict')`。

---

## 7. 作品集交付物清单

### 7.1 GitHub 仓库 README 结构

1. **标题 + 一句话定位**：`MedGuard-ICU｜基于 MIMIC-IV 的脓毒症早期预警与 FHIR 临床接口原型`
2. **问题与动机**：脓毒症早 1 小时治疗生存率提升；"最后一公里"贯通的立意。
3. **架构图**：贴第 1 节的四层图（PNG）。
4. **功能亮点**：6h 窗口、防泄漏切分、SHAP、FHIR R4、可演示界面。
5. **快速开始**：`git clone → venv → pip install -r requirements.txt → 跑合成数据 Demo → uvicorn → streamlit`（3 分钟）。
6. **数据说明**：MIMIC-IV 获取方式（PhysioNet + CITI）、标签定义、特征白名单（链接 DATA_DICTIONARY）。
7. **结果**：指标表 + 图（ROC/PR/混淆矩阵/SHAP）+ Demo 截图/GIF。
8. **项目结构**：第 2 节目录树。
9. **技术栈**。
10. **限制与未来工作**：见下。
11. **免责声明**：非医疗器械，仅供研究演示。
12. **引用/许可**：MIMIC-IV 引用、License。

### 7.2 必交图表与材料
- [ ] 四层架构图（PNG）
- [ ] ROC 曲线、PR 曲线、混淆矩阵、校准曲线
- [ ] SHAP summary + 单样本 waterfall
- [ ] Streamlit Demo 截图（最好 GIF）
- [ ] 指标表格（含基线对比）
- [ ] DATA_DICTIONARY.md、QUICKSTART.md

### 7.3 限制与未来工作（诚实加分）
- 单中心回顾性数据，外部泛化未验证；标签用官方 derived 表但受基线 SOFA=0 假设限制
- 未接真实 FHIR 服务器/EHR，未处理 consent 与实时数据流
- 未做前瞻性验证、未做校准的临床决策曲线分析
- 未来：接 HAPI FHIR、多中心验证、时间外验证、模型监控与漂移检测

### 7.4 面试 15 分钟讲述大纲

| 时间 | 内容 | 要点（一句话钩子） |
|---|---|---|
| 0–2 min | 问题与立意 | "脓毒症每小时延误致死率上升，我想做的不只是模型，而是贯通到临床接口的最后一公里。" |
| 2–5 min | 数据与流水线 | MIMIC-IV、6h 窗口、**按患者切分防泄漏**（主动强调） |
| 5–8 min | 模型与结果 | 为什么选 LightGBM（原生 NaN + 快）；报 PR-AUC/AUROC；与基线对比 |
| 8–10 min | 可解释性 | SHAP 一句话解释"这个患者为什么高危"，临床合理性 |
| 10–13 min | **FHIR 接口 + Demo（差异化亮点）** | 展示报文，讲清"风格而非完整服务器"的取舍，现场跑 Demo |
| 13–14 min | 限制与未来 | 主动讲局限，体现工程成熟度 |
| 14–15 min | 收获与 Q&A 钩子 | "最大的坑是数据泄漏和特征顺序对齐，都靠工程规范解决了。" |

---

## 附录：最小可运行版本（MVP）清单

**目标：先写一个能跑通 "合成数据 → 训练 → 预测 → FastAPI → Streamlit" 的最小闭环，再逐步替换成 MIMIC + SHAP + FHIR。** 先写这 8 个文件：

| # | 文件 | 最小内容 |
|---|---|---|
| 1 | `requirements.txt` | pandas, numpy, lightgbm, scikit-learn, fastapi, uvicorn, streamlit |
| 2 | `config.py` | 数据路径、随机种子、少量超参、特征名列表 |
| 3 | `src/data/make_synthetic.py` | 造 1000 行、10 特征的带标签 CSV |
| 4 | `src/data/features.py` | 最小：读 CSV → 选列 → 返回 X, y（先不做真窗口） |
| 5 | `src/models/train.py` | LightGBM 训练 5 轮 → 存 `model.txt` + `feature_list.json` |
| 6 | `src/models/predict.py` | 单例加载模型 → `predict(features_dict)` 返回概率 |
| 7 | `src/api/app.py` | 只写 `/health` 和 `/predict` 两个 endpoint |
| 8 | `src/demo/streamlit_app.py` | 输入几个数字 → 显示风险概率（直接调 predict.py） |

**跑通命令**
```bash
python src/data/make_synthetic.py
python src/models/train.py
uvicorn src.api.app:app --reload          # 终端 A
streamlit run src/demo/streamlit_app.py   # 终端 B
```

**MVP 验收**：界面输入体征 → 得到风险数字 → API `/docs` 能调 `/predict`。达成后再按阶段 2~6 依次加真实窗口、按患者切分、SHAP、FHIR、指标图，最后补 README 与截图。

> 一句话总结：**先让它跑起来（MVP），再让它正确（防泄漏/评估），最后让它好看好讲（FHIR/界面/作品集）。**
