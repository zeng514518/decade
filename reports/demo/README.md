# Demo 素材说明（静态示意图序列）

> 生成：2026-11-28（11.28 指令 B）｜ 生成脚本：`scripts/make_demo_stills.py`

## 诚实声明（先看这个）

本机未安装 `playwright` / `selenium`，**没有做浏览器录屏，也没有 GIF**。
本目录的三张图是依据真实 Streamlit 界面布局（`src/demo/streamlit_app.py`）与
**v2 模型真实推理结果**（`reports/fhir_sample.json`）绘制的**静态示意图**，
不是浏览器截图，不冒充录屏/动画。用于作品集讲述"输入体征 → 风险仪表盘 → FHIR 报文"这条链路。

## 三张图

| 文件 | 内容 | 对应界面环节 |
|---|---|---|
| `01_input.png` | 侧栏体征输入（70 特征中节选 10 项，含异常值高亮） | 输入体征 |
| `02_dashboard.png` | 风险 28.86% / 告警 high / 阈值 0.0378 / SHAP Top 3 | 风险仪表盘与解释 |
| `03_fhir.png` | `RiskAssessment` 报文关键字段节选 | FHIR 报文预览 |

## 数据溯源（可复现）

- 输入：生理合理的**合成示例值**，患者 ID `DEMO-P001`（明确非真实患者）。
- 模型：`v2.0-challenge2019`，70 特征，风险 0.2886，告警 high。
- 生成链路：`scripts/export_fhir_sample.py` → `reports/fhir_sample.json` → `scripts/make_demo_stills.py` → 本目录三图。
- `occurrenceDateTime = 2026-11-28T21:00:00Z`，`whenPeriod.end = 2026-11-29T03:00:00Z`（6h 窗口）。
- `basis` Top 3：直接胆红素(6h最大值) SHAP −0.6128、吸入氧浓度(历史回填) +0.4975、呼气末二氧化碳(6h最大值) +0.3942。
- 复现命令：
  ```bash
  .venv/Scripts/python.exe scripts/export_fhir_sample.py
  .venv/Scripts/python.exe scripts/make_demo_stills.py
  ```

## 边界

- 真实 MIMIC / Challenge 2019 逐行患者数据**从未**用于本目录素材；素材只含合成示例值与聚合结果。
- `basis` 仍为合规 `Reference.identifier` 占位（Challenge 2019 无真实 FHIR Observation 资源，不臆造 id）。
- 这是研究原型，非医疗器械，不可用于临床决策。
