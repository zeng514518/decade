# 5 分钟跑通（QUICKSTART）· 真实数据主线

> 更新：2026-12-01（连续推进工作块六 · 顺延第 3 项）｜ 定位：**陌生人 / 面试官拿到交付包的第一入口**。
> 本文件为**活跃文档**，已同步到 Challenge 2019 真实数据主线；阶段 0 合成版步骤保留在 §6 作兜底/存档说明。
> 项目总览（第一定稿入口）：[`docs/README.md`](README.md) ｜ 完整复现：[`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) ｜ 逐份口径：[`docs/DELIVERY_MANIFEST.md`](DELIVERY_MANIFEST.md)。
> ⚠️ **研究原型 / 作品集演示。非医疗器械，不可用于任何临床决策。**

---

## 0. 先读这一段：交付包里有什么、没有什么

| 你拿到的 | 说明 |
|---|---|
| ✅ 源码 + 三套**已落盘**模型/评估/图表 | 合成版 / v1（challenge2019）/ v2（challenge2019_v2）产物完全隔离，互不覆盖 |
| ✅ 独立 FHIR R4 样例 `reports/fhir_sample.json` | `DEMO-P001` 合成演示 ID、v2 模型实跑，可直接打开讲 |
| ✅ Demo 静态示意图三张 `reports/demo/` | **静态示意图序列，非浏览器截图 / 非 GIF 录屏**（本机无 playwright/selenium），README 已诚实标注 |
| ❌ **40336 个真实患者 psv 与处理后 CSV** | 隐私红线：**真实数据只在本机 `data/`，从不随交付包外发、从不发云端 AI** |

因此「5 分钟跑通」有两条路，按你的目的选：

- **只想看成果、看闭环**（推荐给面试官）：走 **§1 只读速览**，无需装环境、无需训练，直接看 FHIR 样例 / Demo 图 / 三套评估 JSON 与图表。
- **想验证管线能跑、能改**：走 **§2 一键复现**（合成版全链路，安全、不覆盖任何产物）。真实数据模型的**从零重训**需自行下载公开 Challenge 2019，见 §4。

> **数字口径铁律**（对外只按此说，详见 `VERSION_TALKING_POINTS.md`）：
> v1 **0.714 / 0.1408**＝对外主口径；v2 **0.8593 / 0.4234**＝阶段 2 增强版（**本地切分 / 非榜单**）；
> 跨中心 **0.7697 · 0.7588**＝官方 A/B 两来源**留一中心诊断、非主评估、已剔除主测试集 5866 例**。
> **合成版 0.8678 仅证管线通、无临床意义，绝不写进简历结果。** 三套数字各归各位，不挑高混报。

---

## 1. 只读速览（约 2 分钟，无需训练）

```bash
cd "E:/我的第一个大项目/MedGuard-ICU脓毒症预警"

# 三套主结果（权威数字源，本地患者级切分、非榜单）
cat models/artifacts/challenge2019/eval/eval_summary.json       # v1 0.714 / 0.1408
cat models/artifacts/challenge2019_v2/eval/eval_summary.json    # v2 0.8593 / 0.4234
cat models/artifacts/challenge2019_v2/eval/cross_center_v2.json # 留一中心 0.7697 / 0.7588

# 差异化亮点：FHIR R4 RiskAssessment 样例 + 流程示意图
cat reports/fhir_sample.json
ls reports/demo/                 # 01_input / 02_dashboard / 03_fhir
ls reports/figures/              # 合成 5 张 + challenge2019 3 张 + challenge2019_v2 4 张（共 12 张）
```

想直接讲"为什么预警"：打开 `reports/fhir_sample.json`，`prediction.rationale` 带 SHAP Top 3、`basis` 与之同源——这就是"解释—依据—接口三者一致"。

---

## 2. 一键复现：合成版全链路（约 3 分钟，安全）

**前置**：Python 3.10+（本机实测 3.13）、依赖已装：`pip install -r requirements.txt`。
Windows 用 **Git Bash** 执行；命令统一走仓库自带 `.venv`（**本机默认 `python`(3.13) 没装 pytest，直接用会报 `No module named pytest`**）。

```bash
cd "E:/我的第一个大项目/MedGuard-ICU脓毒症预警"
bash scripts/reproduce_all.sh              # 默认：环境自检 → 合成产物自检（不重训不重评）→ 全套 pytest
```

- 默认模式**最安全**：用已落盘的合成数据与模型，不重新生成、不覆盖任何产物，实跑输出 `90 passed`。
- `bash scripts/reproduce_all.sh --fresh`：重新生成合成数据 + 重训 + 重评（只覆盖合成三件套，真实版产物在子目录、不受影响）。
- `bash scripts/reproduce_all.sh --real`：打印真实数据管线的**分步命令**（不自动执行）。
  ⚠️ 脚本**不会**自动重跑真实数据训练——下载约 40336 文件 + 重评测试集会违反「测试集只评估一次」。

手动分步、以及全套测试，都用 venv 解释器：

> ⚠️ 下面三条 `make_synthetic.py` / `train.py` / `evaluate.py` 等价于 `--fresh` 档：
> **会重新生成合成数据、重训重评并覆盖合成版三件套**（真实数据产物在各自子目录、不受影响）。
> 只想做安全自检请用上面的 `bash scripts/reproduce_all.sh` 默认档，不要照抄这三条。

```bash
PY=.venv/Scripts/python.exe
$PY -m pytest -q                 # 90 passed（唯一正确的全套测试入口）
$PY src/data/make_synthetic.py   # 造合成数据
$PY src/models/train.py          # 训练 + 定阈值 + 落盘三件套 + 画 ROC/PR/reliability
$PY src/models/evaluate.py       # 严谨评估 → models/artifacts/eval/
```

---

## 3. 启动 API 与界面（真实版预测，用 v2 增强版）

`MEDGUARD_DATASET` 环境变量切数据集，**默认 `synthetic`**。想演示真实数据 v2（70 特征、null=未测→NaN 契约）就先设开关：

```bash
# Git Bash / WSL / macOS / Linux
export MEDGUARD_DATASET=challenge2019_v2
# Windows PowerShell 用：$env:MEDGUARD_DATASET="challenge2019_v2"

# 终端 A · API（先激活 venv；或用 .venv/Scripts/python.exe -m uvicorn）
uvicorn src.api.app:app --reload          # 文档 http://127.0.0.1:8000/docs
# 终端 B · 界面
streamlit run src/demo/streamlit_app.py
```

4 个 endpoint：`GET /health` · `GET /model/info` · `POST /predict` · `POST /fhir/RiskAssessment`。

> **v2 界面与旧版不同**：侧栏 70 个 slider 从 `FEATURE_NAMES`/`FEATURE_RANGES` **动态生成**（`*_winmax` 窗内最大值 / `*_fill` 历史回填均值），
> 不再是旧版 11 字段、也不再是"把乳酸调到 5.0"那种写死说法。把任一体征调向异常方向，观察风险仪表盘、SHAP Top 3 与下方 FHIR 报文同步变化。
> v2 下未测化验在 API 里传 `null`（=未测→NaN，LightGBM 原生处理）；v1 契约不变、字段全必填。

---

## 4. 三套数据集与产物路径（`config.py` 开关，互不覆盖）

| 数据集 | 开关值 | 数据 CSV | 模型/评估目录 | 特征数 |
|---|---|---|---|---:|
| 合成版 | `synthetic`（默认） | `data/synthetic/synthetic_icu.csv` | `models/artifacts/` | 11 |
| Challenge 2019 v1 | `challenge2019` | `data/challenge2019/processed/challenge2019_dataset.csv` | `models/artifacts/challenge2019/` | 11 |
| Challenge 2019 v2 | `challenge2019_v2` | `data/challenge2019_v2/processed/challenge2019_v2_dataset.csv` | `models/artifacts/challenge2019_v2/` | 70 |

`FEATURE_NAMES` 随开关自动切 11 ↔ 70，train / evaluate / predict / explain / API 无需改代码。

**从零复现真实数据**（公开免认证，需自行下载）：见 `scripts/download_challenge2019.py`（boto3 + 公开 S3，按 manifest 下载，A 集编号跳号不能假设连续）与 `REPRODUCIBILITY.md` §3。
正式发布一律走 canonical 重建，缓存仅日常迭代用。**测试集索引 `test_indices.npy` 落盘复用、只评估一次；跨中心已剔除主测试集并有零重叠硬断言。**

---

## 5. 常见问题（已按真实主线更新）

**Q：默认 `python` 跑 pytest 报 `No module named pytest`？**
A：本机默认 Python 3.13 未装 pytest。全套测试必须 `.venv/Scripts/python.exe -m pytest -q`（`compileall`/`py_compile` 用默认 python 即可）。

**Q：提示找不到 config？**
A：所有命令都在**项目根目录**执行；脚本内部已把根目录加入 `sys.path`。

**Q：端口 8000 被占用？**
A：`uvicorn src.api.app:app --reload --port 8001`。Streamlit 是进程内直接调 predict（MVP 起不走网络），一般不涉及端口。

**Q：真实数据怎么接？MIMIC-IV 呢？**（旧版此处写 MIMIC-IV，已过时）
A：真实主线是 **PhysioNet/CinC Challenge 2019**（公开、免认证、40336 例、严格 Sepsis-3、6h 窗口），见 `docs/LOAD_CHALLENGE2019_NOTES.md`、`docs/REPRODUCIBILITY.md`。
MIMIC-IV（94,458 ICU stays、需 credentialing + 自建标签）是**认证到位后的增强项、不进关键路径**，认证卡在导师邮件不影响投递。PhysioNet 认证延后、不设截止。

**Q：LightGBM 加载模型报错 / 中文路径问题？**
A：Windows 中文路径坑——LightGBM C 层读写模型不认中文路径，`train.py`/`predict.py` 已走 ASCII 临时路径中转，**不要把 `model.txt` 移到含中文的路径再加载**。

---

## 6. 附：阶段 0 合成版兜底（存档说明）

> 以下为 2026-11-18 阶段 0（MVP）的原始最小步骤，**只为"证明管线骨架能通"**；顶层 `README.md` 已明确标注为历史存档。
> 合成基线 AUROC **0.8678** / AUPRC 0.5842 是信号干净的虚高值，**只证管线通、无临床意义、绝不写进简历**。当前主结果是 Challenge 2019 真实数据（见 §0、§1）。

```bash
python src/data/make_synthetic.py                 # 造数据
python src/models/train.py                        # 训练、落盘三件套、画 ROC/PR
uvicorn src.api.app:app --reload                  # API（合成版 11 字段）
streamlit run src/demo/streamlit_app.py           # 界面（合成版 11 slider）
```

合成版 question（旧）：「把乳酸调 5.0、平均动脉压调 60 观察风险上升」——仅适用于合成版 11 字段；v2 真实版见 §3 动态 slider。
