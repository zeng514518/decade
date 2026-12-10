#!/bin/sh
# Cloud deploy entry for the pure-HTTP web demo.
# Bind 0.0.0.0; load real v2 model; no WebSocket/Streamlit.
export MEDGUARD_DATASET=challenge2019_v2
# 平台有时不注入 PORT，兜底写死 3000（探针探测端口），避免 --port 空参数导致启动失败。
PORT="${PORT:-3000}"
exec uvicorn webapp:app --host 0.0.0.0 --port "$PORT"
