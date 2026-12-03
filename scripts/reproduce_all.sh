#!/usr/bin/env bash
# MedGuard-ICU 一键复现脚本
# ---------------------------------------------------------------------------
# 默认：环境自检 → 合成产物自检（不重训不重评）→ 全套 pytest；
#       不重新生成合成数据、不覆盖任何已落盘产物，安全可重复。
# 可选：--fresh   重新生成合成数据并训练（会覆盖合成版三件套，真实数据产物不受影响）。
# 可选：--real    仅打印真实数据管线的分步命令（不自动执行；需先下载数据，产物隔离到子目录）。
#
# 用法（Git Bash / WSL / Linux / macOS）：
#   bash scripts/reproduce_all.sh              # 默认安全自检 + 全套 pytest（推荐，秒级~分钟级）
#   bash scripts/reproduce_all.sh --fresh      # 重建合成数据 + 训练 + 评估
#   bash scripts/reproduce_all.sh --real       # 打印真实数据分步命令（不自动执行；需数据已下载）
#   bash scripts/reproduce_all.sh --fresh --real
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/Scripts/python.exe"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || command -v python || true)"
fi
if [ -z "$PY" ]; then
  echo "[ERROR] 找不到 Python，请创建 .venv 或把 python 加入 PATH" >&2
  exit 1
fi
echo "[INFO] Python: $PY  ($($PY -c 'import sys; print(sys.version.split()[0])'))"

FRESH=0
REAL=0
for arg in "$@"; do
  case "$arg" in
    --fresh) FRESH=1 ;;
    --real)  REAL=1 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "[WARN] 未知参数 $arg（忽略）" ;;
  esac
done

echo ""
echo "==================== 0/4 环境自检 ===================="
$PY -c "import pandas, numpy, sklearn, matplotlib, lightgbm, shap, fastapi, pytest; print('[OK] 关键依赖可导入')"

echo ""
echo "==================== 1/4 合成版数据 ===================="
if [ "$FRESH" -eq 1 ]; then
  echo "[INFO] --fresh：重新生成合成数据（覆盖 synth CSV）"
  $PY src/data/make_synthetic.py
else
  echo "[INFO] 使用仓库内已落盘的合成数据，不重新生成（如需重建加 --fresh）"
  $PY -c "import pandas as pd; from config import SYNTH_CSV; d=pd.read_csv(SYNTH_CSV); print(f'[OK] 合成数据 {SYNTH_CSV.name}: {len(d)} 行')"
fi

echo ""
echo "==================== 2/4 合成版训练 + 评估 ===================="
if [ "$FRESH" -eq 1 ]; then
  echo "[INFO] --fresh：重训合成模型（覆盖合成版三件套；真实版产物在子目录，不受影响）"
  $PY src/models/train.py
  $PY src/models/evaluate.py
else
  echo "[INFO] 使用已落盘的合成模型与评估产物（不重训、不重评）"
  $PY -c "from config import ARTIFACT_DIR; print(f'[OK] 模型目录 {ARTIFACT_DIR}')"
fi

echo ""
echo "==================== 3/4 真实数据管线（可选 --real） ===================="
if [ "$REAL" -eq 1 ]; then
  echo "[INFO] 真实数据管线：需 data/challenge2019/raw 已下载（见 scripts/download_challenge2019.py）"
  echo "[INFO] v1（11 特征）："
  echo "  MEDGUARD_DATASET=challenge2019 $PY src/models/train.py"
  echo "  MEDGUARD_DATASET=challenge2019 $PY src/models/evaluate.py"
  echo "[INFO] v2（70 特征，阶段 2 增强版）："
  echo "  MEDGUARD_DATASET=challenge2019_v2 $PY src/models/train.py"
  echo "  MEDGUARD_DATASET=challenge2019_v2 $PY src/models/evaluate.py"
  echo "[INFO] 端到端闭环核对："
  echo "  MEDGUARD_DATASET=challenge2019_v2 $PY scripts/smoke_challenge2019_v2.py"
  echo "[WARN] 本脚本不自动重跑真实数据训练（下载约 40k 文件 + 重评测试集，违反'测试集只评估一次'）。"
  echo "        如需从零复现真实数据，按 docs/REPRODUCIBILITY.md 分步手动执行。"
else
  echo "[INFO] 跳过真实数据管线（加 --real 查看步骤；默认不重评测试集）"
fi

echo ""
echo "==================== 4/4 测试 ===================="
$PY -m pytest -q

echo ""
echo "[DONE] 合成版全链路复现完成。"
