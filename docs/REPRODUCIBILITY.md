# 复现指南（REPRODUCIBILITY）

> 生成：2026-11-26 ｜ 目标：**陌生人 5 分钟跑通合成版全链路**，并给出三套数据集的切换与产物路径。
> 测试基线：**90 passed**（79 原有 + 4 条 v2 专属 + 2 条 CARD-10 人口学测试 + 3 条 v2 NaN 契约测试 + 1 条 S-C13 Inf 契约测试 + 1 条 S-C12a v2 最大值规则测试）。固定 `SEED=42`，结果 deterministic。

---

## 0. 快速开始（推荐，5 分钟）

```bash
# 1) 进入项目（Windows 用 Git Bash；Linux/macOS 用终端）
cd "E:/我的第一个大项目/MedGuard-ICU脓毒症预警"

# 2) 环境：用仓库自带 .venv（若没有则先建）
#    Windows: py -3.13 -m venv .venv && .venv/Scripts/python.exe -m pip install -r requirements.txt
#    Linux:   python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt

# 3) 一键复现（默认安全：环境自检 → 合成产物自检 → 全套 pytest，不重训不重评）
bash scripts/reproduce_all.sh
```

默认模式**安全**：使用仓库已落盘的合成数据与模型，不重新生成、不覆盖任何产物，只跑环境自检 + 测试。实跑输出：`90 passed`。

```bash
bash scripts/reproduce_all.sh --fresh   # 才重新生成合成数据 + 重训 + 重评（覆盖合成三件套，真实版不受影响）
bash scripts/reproduce_all.sh --real    # 打印真实数据管线的分步命令（不自动执行，见 §4）
```

---

## 1. 环境要求

- Python 3.10+（本机实测 3.13.14），pytest 8+。
- 关键依赖已在 `requirements.txt` 锁定：
  - 主链：`pandas<3` / `numpy<3` / `scikit-learn<2` / `lightgbm<5` / `matplotlib<4` / `shap==0.54.1`（**pin 死**，SHAP 输出格式在 0.54 前后不兼容）。
  - 接口：`fastapi<1` / `uvicorn<1` / `httpx<1` / `streamlit<2` / `pyarrow<20`。
  - 数据下载：`boto3<2`（仅下载 Challenge 2019 用，公开 S3 无需凭证）。
- Windows 中文路径坑：LightGBM 的 C 层读写模型不认中文路径，`train.py` / `predict.py` 已走 ASCII 临时路径中转，**不要直接把 model.txt 移到含中文的路径再加载**。

安装：
```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

---

## 2. 三套数据集与产物路径（隔离，互不覆盖）

项目用环境变量 `MEDGUARD_DATASET` 切换，默认 `synthetic`。所有会产出的路径（模型、阈值、评估、图表、数据 CSV）随之重定向到各自子目录：

| 数据集 | 开关值 | 数据 CSV | 模型/评估目录 | 图表目录 | 特征数 |
|---|---|---|---|---|---:|
| 合成版 | `synthetic`（默认） | `data/synthetic/synthetic_icu.csv` | `models/artifacts/` | `reports/figures/` | 11 |
| Challenge 2019 v1 | `challenge2019` | `data/challenge2019/processed/challenge2019_dataset.csv` | `models/artifacts/challenge2019/` | `reports/figures/challenge2019/` | 11 |
| Challenge 2019 v2 | `challenge2019_v2` | `data/challenge2019_v2/processed/challenge2019_v2_dataset.csv` | `models/artifacts/challenge2019_v2/` | `reports/figures/challenge2019_v2/` | 70 |

`FEATURE_NAMES` 随之自动切换（11 ↔ 70），下游 train/evaluate/predict/explain/API 无需改代码。

---

## 3. 合成版全链路（手动分步，等价于一键脚本）

```bash
PY=.venv/Scripts/python.exe

$PY src/data/make_synthetic.py     # 生成合成数据 → data/synthetic/synthetic_icu.csv（1600 行）
$PY src/models/train.py            # 训练 + 在验证集定阈值 + 落盘三件套 + 画 ROC/PR/reliability
$PY src/models/evaluate.py         # 严谨评估 → models/artifacts/eval/（六件套：v2 目录才多一件 cross_center_v2.json）
$PY -m pytest -q                   # 90 passed
```

合成基线：AUROC **0.8678** / AUPRC 0.5842 —— 这是**信号干净的虚高值，仅证管线通，绝不能当主结果写**（真实数据才是主结果，见 §5）。

---

## 4. 真实数据管线（Challenge 2019，公开数据、无需认证）

> **测试集只评估一次**：v1/v2 的切分索引已落盘（`test_indices.npy`）。从零复现才需要重训重评，且要单独标注；日常复现**不要**重跑评估。

### 4.1 下载（首次，约 243 MB / 40336 文件）

```bash
bash scripts/list_pages.sh          # 逐页 curl 拉 S3 manifest（A/B 各一份，编号有跳号，必须按 manifest）
$PY scripts/list_challenge2019.py   # 整理清单
$PY scripts/download_challenge2019.py  # boto3 get_object，断点续传 + 大小校验
```
产物：`data/challenge2019/raw/training_setA/`、`training_setB/`。

### 4.2 v1 管线（11 特征，阶段 1 基线）

```bash
$PY src/data/load_challenge2019.py                          # psv → CSV（39101 行），患者级切分
MEDGUARD_DATASET=challenge2019 $PY src/models/train.py       # 训练 v1
MEDGUARD_DATASET=challenge2019 $PY src/models/evaluate.py    # 评估 v1
MEDGUARD_DATASET=challenge2019 $PY scripts/smoke_challenge2019.py  # 端到端同源核对
```

### 4.3 v2 管线（70 特征，阶段 2 增强版）

```bash
$PY src/data/load_challenge2019_v2.py                        # psv → CSV（canonical 重建约 19 分钟；
                                                            # 或从 full_features.csv 缓存秒级提取，逐元素等价）
MEDGUARD_DATASET=challenge2019_v2 $PY src/models/train.py
MEDGUARD_DATASET=challenge2019_v2 $PY src/models/evaluate.py
MEDGUARD_DATASET=challenge2019_v2 $PY scripts/smoke_challenge2019_v2.py   # SHAP/FHIR 闭环核对
MEDGUARD_DATASET=challenge2019_v2 $PY scripts/cross_center_v2.py          # 跨中心 A↔B 诊断（独立产物）
```

> **缓存纪律（CARD-10 M-A3）**：`full_features.csv` 缓存仅用于日常快速迭代。
> **正式发布 / 对外复现一律走 canonical 重建**（不传 `cache_csv`，从原始 psv 重建），
> 避免旧版缓存的特征语义漂移未被发现。测试 `test_canonical_psv_matches_dataset_cache`
> 已抽检 A/B 双中心各 40 例逐元素等价；canonical 是全量正确性的最终保障。

---

## 5. 复现结果对账（与文档一致）

| 数据集 | AUROC | AUPRC | 身份 / 对外口径 |
|---|---:|---:|---|
| 合成版 | 0.8678 | 0.5842 | 仅证管线通，**不作主结果** |
| Challenge 2019 v1 | 0.714 | 0.1408 | 阶段 1 基线，**对外主口径**（本地切分、非榜单） |
| Challenge 2019 v2 | 0.8593 | 0.4234 | 阶段 2 增强版，必须标注"本地切分 / 非榜单" |
| 跨中心 A→B / B→A | 0.7697 / 0.7588 | 0.190 / 0.204 | 独立诊断，已剔除主测试集 5866 例，非主评估 |

三套数字各归各位，**不挑高混报**。详细口径见 `docs/VERSION_TALKING_POINTS.md` 与 `DECISIONS.md` §16–§17。

---

## 6. 常见问题

- **`pip install shap` 装错版本**：必须 `shap==0.54.1`（已 pin）；新版 SHAP 对 LightGBM 输出 list of ndarray，与本项目的 `expected_value` 取值逻辑不兼容。
- **pytest 有 9 条 warning**：均为上游库弃用提示（SHAP list 输出、starlette/httpx），不影响结果；90 passed 是全绿。
- **改了 `MEDGUARD_DATASET` 却读到旧模型**：检查 `config.py` 里 `ARTIFACT_DIR` 是否指向子目录，确认对应数据集已训练过。
- **真实数据测试集别重评**：切分索引落盘复用；跨中心是独立诊断，不碰主测试集。
