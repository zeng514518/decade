# 作品集素材清单（定稿 · 真实数据双版本）

> 建立：2026-11-25（合成阶段草稿）｜ 定稿：2026-11-28（11.28 指令 A）｜ 维护：念安
> 用途：投递前逐项核对"该有的成品在不在、叫什么都写清楚"，以及每份成品该用什么口径讲。
> **口径基准**：[VERSION_TALKING_POINTS.md](VERSION_TALKING_POINTS.md)；数字源
> `models/artifacts/*/eval/eval_summary.json`、`models/artifacts/challenge2019_v2/eval/cross_center_v2.json`。
> 铁律：三套数字各归各位，不挑高混报；**合成版 0.8678 仅管线验证，无临床意义，不写进简历结果**。

---

## 一、主结果速览（投递 / 简历只按此表）

| 版本 | AUROC | AUPRC | Brier | 身份与对外口径 |
|---|---:|---:|---:|---|
| **v1** | **0.714** | 0.1408 | 0.0512 | 阶段 1 忠实基线，11 特征、严格 6h 单点预警。**对外主口径** |
| **v2** | **0.8593** | 0.4234 | 0.0411 | 阶段 2 增强版，70 特征 + 历史回填。必须带"**本地切分 / 非榜单**" |
| 跨中心 | 0.7697 / 0.7588 | 0.1898 / 0.2038 | 0.0371 / 0.0616 | A→B / B→A 留一中心诊断，**已剔除主测试集 5866 例**，**非主评估** |
| 合成版 | 0.8678 | 0.5842 | 0.1126 | 仅管线验证，**不得当主结果**；n=240、患病率 0.1792 |

- 共同前缀（三套真实数字都要带）：PhysioNet/CinC **Challenge 2019 公开数据**、本地患者级切分（70/15/15，SEED=42）、**非官方隐藏测试集、非榜单成绩**。
- 主测试集 n=5866、患病率 0.0561（AUPRC 随机基线）；阈值 v1 0.0383 / v2 0.0378（验证集反推，约束 sensitivity≥0.80）。
- 特征数 v1 11 / v2 70（34 生理列 × {6h最大值, 历史回填} + Age/Gender）。
- 测试基线：**90 passed**（79 原有 + 4 条 v2 + 2 条 CARD-10 人口学 + 3 条 v2 NaN 契约 + 1 条 S-C13 Inf + 1 条 S-C12a v2 最大值规则）。
- v1 产物零改动；跨中心 gap≈0.095 是中心间漂移证据，**不说"证明不过拟合"**，不说"漂移 0.0207"。

---

## 二、图表清单（`reports/figures/`，共 12 张，逐一核对存在）

### 2.1 合成阶段（根目录，5 张）
| 文件 | 大小 | 内容 | 生成处 |
|---|---:|---|---|
| `roc.png` | 27,904 B | ROC 曲线 | `train.py` / `evaluate.py` |
| `pr.png` | 29,229 B | PR 曲线 | `train.py` / `evaluate.py` |
| `reliability.png` | 50,846 B | 校准曲线 + Wilson 95% 误差棒 | `evaluate.py::plot_reliability` |
| `shap_summary.png` | 105,995 B | 全局特征重要性蜂群图 | `explain.py::plot_summary` |
| `shap_waterfall.png` | 68,161 B | 单样本归因瀑布图 | `explain.py::plot_waterfall` |

### 2.2 v1 真实数据（`reports/figures/challenge2019/`，3 张）
`roc.png` 36,769 B ｜ `pr.png` 29,988 B ｜ `reliability.png` 46,231 B

### 2.3 v2 增强版（`reports/figures/challenge2019_v2/`，4 张）
`roc.png` 31,385 B ｜ `pr.png` 32,833 B ｜ `reliability.png` 59,035 B ｜
`decision_curve.png`（11-29 新增，验证集 DCA，非主评估）

> **口径说明**：v1/v2 只落盘 ROC / PR / 可靠性三件套；SHAP 全局与瀑布图目前只在合成版落盘，
> 真实版 SHAP 通过 API `/predict` 与 Streamlit 实时输出（见 §五、§六）。这是事实，不补画不存在的图。
> 图标题/特征名保持英文以避 Windows 中文乱码，视觉核验通过（W2）。

---

## 三、评估与模型产物（`models/artifacts/`，三套完全隔离）

### 3.1 评估产物
| 目录 | 件数 | 文件 |
|---|---:|---|
| `models/artifacts/eval/`（合成） | 6 | `eval_summary.json`、`calibration_table.csv`、`subgroup_metrics.csv`、`false_positive_review.csv`、`leakage_audit.csv`、`test_indices.npy` |
| `models/artifacts/challenge2019/eval/`（v1） | 6 | 同上六件 |
| `models/artifacts/challenge2019_v2/eval/`（v2） | **7** | 同上六件 + `cross_center_v2.json`（留一中心诊断结果） |

> ⚠️ **命名提醒**：11.25 指令里写的 `metrics.json` 实际叫 **`eval_summary.json`**。以后说"指标文件"以此为准。

### 3.2 模型三件套（每套各一份，互不覆盖）
| 数据集 | 路径 | 说明 |
|---|---|---|
| 合成 | `models/artifacts/` | `model.txt` + `feature_list.json`（11 特征）+ `threshold.json`（0.1547） |
| v1 | `models/artifacts/challenge2019/` | `model.txt` + `feature_list.json`（11 特征）+ `threshold.json`（0.0383） |
| v2 | `models/artifacts/challenge2019_v2/` | `model.txt` + `feature_list.json`（70 特征）+ `threshold.json`（0.0378） |

### 3.3 复现性防线
三套 `test_indices.npy` 均落盘复用，**测试集只评估一次**；跨中心已剔除主测试集并有零重叠硬断言。

---

## 四、代码与测试

- **源码**：`config.py` + `src/data/`（6 模块）/ `src/models/`（4）/ `src/api/`（2）/ `src/demo/`（1）。
- **关键脚本**：`scripts/reproduce_all.sh`（默认安全 / `--fresh` / `--real`）、`cross_center_v2.py`、
  `download_challenge2019.py`、`export_fhir_sample.py`、`make_demo_stills.py`、`smoke_challenge2019*.py`、`bench_api.py`。
- **测试**：11 个测试文件、**90 passed**；含零未来信息泄漏硬证明、Age/Gender t 前恒定、
  v2 未测化验 null→NaN 契约、FHIR R4 字段合法性。
- **依赖**：`requirements.txt`（区间版本；锁定为可选项，见 §七遗留）。

---

## 五、数据（**仅本机，不进交付**）

| 路径 | 内容 | 处置 |
|---|---|---|
| `data/synthetic/synthetic_icu.csv` | 400 患者 × 4 次采样，合成 | 可交付但须标"无临床意义" |
| `data/challenge2019/raw/training_setA|B/` | 40,336 个真实 psv | **绝不入库/交付**，`.gitignore` 已排除 |
| `data/challenge2019*/processed/` | 处理后真实 CSV | **仅本机**，`.gitignore` 已排除 |

隐私红线：真实患者数据从未发往任何云端 AI；对外只发代码规格与聚合指标。

---

## 六、FHIR 样例（2026-11-28 已补缺口）

- 文件：`reports/fhir_sample.json` —— 独立可打开的 FHIR R4 `RiskAssessment` 资源。
- 生成：`scripts/export_fhir_sample.py`（v2 模型实跑，可复现）。
- 内容：`DEMO-P001`（**合成演示 ID，非真实患者**）、`occurrenceDateTime = 2026-11-28T21:00:00Z`、
  `whenPeriod.end = 2026-11-29T03:00:00Z`、风险 0.2886 / high、`basis` 3 项（与 SHAP Top 3 同源）、
  `mitigation` 顶层字符串、免责声明。
- 无真实患者数据；`basis` 仍是合规 `Reference.identifier` 占位。

---

## 七、Demo 素材（2026-11-28 已补缺口）

- 文件：`reports/demo/01_input.png`、`02_dashboard.png`、`03_fhir.png` + `reports/demo/README.md`。
- 生成：`scripts/make_demo_stills.py`，数据源为 §六的真实模型输出。
- **诚实标注**：静态示意图序列，**非浏览器截图、非 GIF/录屏**（本机无 playwright/selenium）。

---

## 八、投递前核对顺序

1. 按 §一 表逐项核对：README / 技术报告 / 讲述稿 / DELIVERY_MANIFEST 的数字与口径前缀。
2. 按 §二/§三 核对图表 12 张、评估 19 件、模型三件套 3×3 是否齐全。
3. `pytest tests/` 全绿（90 passed）+ `compileall` 通过。
4. 核对 `.gitignore` 已列真实 psv / processed CSV / `.venv` / 缓存排除规则；
   **本仓库当前未初始化 git**，按 §五目录清单人工确认交付包不含真实数据。
5. 栖迟最终验收 → 投递。

---

## 九、遗留项（不阻断投递，诚实标注）

| 项 | 状态 |
|---|---|
| `requirements.txt` 锁定版本 | 仍为区间版本；锁定为可选项，不阻断复现（脚本已注明依赖来源） |
| v1/v2 真实版 SHAP 静态图 | 未落盘；实时解释由 API / Streamlit 覆盖，不补画 |
| S4 `basis` 换真实 Observation | 挂起（Challenge 2019 无真实 FHIR Observation，不臆造 id） |
| 官方隐藏测试集评测 | 无权限；所有数字标注本地切分、非榜单 |
| M-C11 fill 归因（11-30 反向裁决） | 撤销"主要是生理信号"；当前口径为"护理强度代理、t 前合法、非标签泄漏、跨中心需警惕"，见 `ABLATION_MEASUREMENT_BIAS.md` §6 |

---

## 变更记录
- 2026-11-25：初稿。合成阶段 5 图 + 6 评估产物 + 3 模型件齐全，识别 5 项缺口，澄清 `metrics.json` 实为 `eval_summary.json`。
- 2026-11-28：定稿。升级为真实数据双版本口径；三套产物逐文件核实；补 FHIR 样例与 Demo 静态示意图；
  90 passed 基线；列出 4 项不阻断遗留。
