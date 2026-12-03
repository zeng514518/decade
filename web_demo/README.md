# 网页演示版（外发部署版）

纯 HTTP 单页演示（无 WebSocket / Streamlit），三接口：`GET /`、`GET /api/config`、`POST /api/predict`。
复用主项目 `config.py` / `src.models.predict` / `src.api.fhir`，模型与数字口径与 v2 同源。

`static/index.html` 即当前在线演示界面，含：70 项指标实时状态、6h 峰值 / 历史回填分组展示、
高风险人群登记簿、健康样例与危急值提示、SHAP 解释、FHIR R4 报文、预测后动态布局。

## 本地运行
1. 需先备好 v2 模型：`models/artifacts/challenge2019_v2/model.txt`（本仓库出于体积与口径考虑未随附），
   用 `scripts/` 的训练脚本本地生成，或切换到合成版数据。
2. `pip install -r requirements.txt`
3. `MEDGUARD_DATASET=challenge2019_v2 uvicorn webapp:app --host 0.0.0.0 --port 8000`

在线演示：https://medguard-web.app.workbuddy.host/?sharecode=GJP2CCR676

隐私：网页仅合成样例交互，不含任何真实患者数据。
