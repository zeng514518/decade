"""
全局配置：路径、随机种子、特征列表、模型超参。

统一用 pathlib 拼相对路径，避免 Windows 反斜杠与工作目录差异导致的问题。
改任何"魔法数字"都来这里改，不要散落在各个脚本里。
"""
import os
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# 数据集开关（2026-11-26）：真实数据训练时用环境变量 MEDGUARD_DATASET=challenge2019
# 把所有"会产出的路径"重定向到隔离子目录，绝不覆盖合成版三件套/评估产物。
# 合成版（未设或 synthetic）保持原路径不变——测试与可复现兜底完全不受影响。
DATASET = os.environ.get("MEDGUARD_DATASET", "synthetic").strip().lower()
if DATASET not in ("synthetic", "challenge2019", "challenge2019_v2"):
    raise ValueError(f"未知 MEDGUARD_DATASET={DATASET!r}（可选 synthetic / challenge2019 / challenge2019_v2）")
_REAL = DATASET in ("challenge2019", "challenge2019_v2")
_V2 = DATASET == "challenge2019_v2"
# 供下游统一判断"真实数据"（而非合成演示），避免各处重复写 == 判断漏掉 v2。
IS_REAL = _REAL

SYNTH_DIR = DATA_DIR / "synthetic"
PROCESSED_DIR = DATA_DIR / "processed"
_ARTIFACT_BASE = ROOT / "models" / "artifacts"
# v1/v2 各自独立子目录，绝不互相覆盖；合成版保持原路径。
_ARTIFACT_SUBDIR = "challenge2019_v2" if _V2 else ("challenge2019" if DATASET == "challenge2019" else None)
ARTIFACT_DIR = (_ARTIFACT_BASE / _ARTIFACT_SUBDIR) if _ARTIFACT_SUBDIR else _ARTIFACT_BASE
EVAL_ARTIFACT_DIR = ARTIFACT_DIR / "eval"   # 严谨评估产物（与模型三件套同批落盘）
_FIGURE_BASE = ROOT / "reports" / "figures"
FIGURE_DIR = (_FIGURE_BASE / _ARTIFACT_SUBDIR) if _ARTIFACT_SUBDIR else _FIGURE_BASE

SYNTH_CSV = SYNTH_DIR / "synthetic_icu.csv"
# 真实数据训练：train.py 的 load_data() 需要指向处理好的 CSV。
# v1=challenge2019（11 特征），v2=challenge2019_v2（70 特征增强版），互不影响。
if _V2:
    DATA_CSV = DATA_DIR / "challenge2019_v2" / "processed" / "challenge2019_v2_dataset.csv"
elif DATASET == "challenge2019":
    DATA_CSV = DATA_DIR / "challenge2019" / "processed" / "challenge2019_dataset.csv"
else:
    DATA_CSV = SYNTH_CSV
MODEL_PATH = ARTIFACT_DIR / "model.txt"
FEATURE_LIST_PATH = ARTIFACT_DIR / "feature_list.json"
THRESHOLD_PATH = ARTIFACT_DIR / "threshold.json"
# 复现性防线（Claude 建议#2，2026-11-20）：train 落盘测试集索引，eval 必须复用，
# 避免数据重生成/SEED 变动后评估到不同测试集，守住"测试集只评估一次"。
TEST_INDICES_PATH = EVAL_ARTIFACT_DIR / "test_indices.npy"

for _d in (SYNTH_DIR, PROCESSED_DIR, ARTIFACT_DIR, EVAL_ARTIFACT_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- 可复现 ----------
SEED = 42

# ---------- 特征 ----------
# v1（合成 + challenge2019）：11 特征共用一套名字。
FEATURE_NAMES_V1 = [
    "hr_mean_6h",        # 心率 6h 均值
    "map_mean_6h",       # 平均动脉压 6h 均值
    "spo2_mean_6h",      # 血氧饱和度 6h 均值
    "temp_max_6h",       # 体温 6h 最高
    "rr_mean_6h",        # 呼吸频率 6h 均值
    "lactate_max_6h",    # 乳酸 6h 最高
    "wbc_mean_6h",       # 白细胞计数 6h 均值
    "creatinine_mean_6h",# 肌酐 6h 均值
    "urine_output_6h",   # 6h 尿量
    "age",               # 年龄
    "gender",            # 性别 0/1
]

# v2（challenge2019_v2）：34 生理列 × {窗口最大值, 历史回填均值} + Age/Gender = 70。
# 与 src/data/load_challenge2019_v2.py 共用这一份定义（单一真相源）。
V2_SENSOR_COLS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
V2_FEATURE_NAMES = [f"{c}_{s}" for c in V2_SENSOR_COLS for s in ("winmax", "fill")] + ["Age", "Gender"]
assert len(V2_FEATURE_NAMES) == 70

# 下游 train/evaluate/predict/explain 统一读 FEATURE_NAMES，按数据集自动切换。
FEATURE_NAMES = V2_FEATURE_NAMES if _V2 else FEATURE_NAMES_V1
LABEL = "sepsis_label"

# ---------- 正常参考区间（仅演示标注，非临床阈值） ----------
# 成人常见参考区间，来源为通用临床常识，不同实验室/仪器有差异。
# 用途：Streamlit 界面在滑块旁标注"正常 xx–yy"，方便演示把指标调向异常方向。
# 边界：不参与任何模型计算、阈值判定、评估或 API 契约；不是项目结果数字口径。
# v1 按特征名；v2 按 34 个基础生理列名（winmax / fill 两种聚合共用同一区间）。
NORMAL_RANGES_V1 = {
    "hr_mean_6h": (60, 100, "bpm"),
    "map_mean_6h": (70, 100, "mmHg"),
    "spo2_mean_6h": (95, 100, "%"),
    "temp_max_6h": (36.0, 37.3, "℃"),
    "rr_mean_6h": (12, 20, "/min"),
    "lactate_max_6h": (0.5, 2.2, "mmol/L"),
    "wbc_mean_6h": (4.0, 11.0, "10⁹/L"),
    "creatinine_mean_6h": (0.6, 1.2, "mg/dL"),
    "urine_output_6h": (200, 800, "mL/6h"),
    "age": None,      # 年龄无"正常区间"概念
    "gender": None,   # 性别为分类变量
}

NORMAL_RANGES_V2_BASE = {
    "HR": (60, 100, "bpm"), "O2Sat": (95, 100, "%"), "Temp": (36.0, 37.3, "℃"),
    "SBP": (90, 120, "mmHg"), "MAP": (70, 100, "mmHg"), "DBP": (60, 80, "mmHg"),
    "Resp": (12, 20, "/min"), "EtCO2": (35, 45, "mmHg"),
    "BaseExcess": (-2, 2, "mmol/L"), "HCO3": (22, 26, "mmol/L"),
    "FiO2": (21, 40, "%"), "pH": (7.35, 7.45, ""), "PaCO2": (35, 45, "mmHg"),
    "SaO2": (95, 100, "%"), "AST": (0, 40, "U/L"), "BUN": (7, 20, "mg/dL"),
    "Alkalinephos": (40, 130, "U/L"), "Calcium": (8.5, 10.5, "mg/dL"),
    "Chloride": (98, 107, "mmol/L"), "Creatinine": (0.6, 1.2, "mg/dL"),
    "Bilirubin_direct": (0, 0.3, "mg/dL"), "Glucose": (70, 140, "mg/dL"),
    "Lactate": (0.5, 2.2, "mmol/L"), "Magnesium": (1.7, 2.2, "mg/dL"),
    "Phosphate": (2.5, 4.5, "mg/dL"), "Potassium": (3.5, 5.0, "mmol/L"),
    "Bilirubin_total": (0.3, 1.2, "mg/dL"), "TroponinI": (0, 0.04, "ng/mL"),
    "Hct": (36, 48, "%"), "Hgb": (12, 16, "g/dL"), "PTT": (25, 35, "s"),
    "WBC": (4.0, 11.0, "10⁹/L"), "Fibrinogen": (200, 400, "mg/dL"),
    "Platelets": (150, 400, "10⁹/L"),
    "Age": None, "Gender": None,
}
SUBJECT = "subject_id"

# ---------- 模型 ----------
MODEL_PARAMS = dict(
    objective="binary",
    metric=["auc", "average_precision"],
    learning_rate=0.05,
    num_leaves=15,
    min_data_in_leaf=20,
    feature_fraction=0.9,
    bagging_fraction=0.9,
    bagging_freq=1,
    verbose=-1,
    seed=SEED,
    feature_fraction_seed=SEED,
    bagging_seed=SEED,
    deterministic=True,
    force_row_wise=True,
)
NUM_BOOST_ROUND = 300
EARLY_STOPPING = 30

# ---------- 预警 ----------
HORIZON_HOURS = 6           # 预测窗口：未来 6h
DEFAULT_THRESHOLD = 0.5     # 阶段 3 会被验证集上反推的阈值覆盖
ALERT_LOW, ALERT_HIGH = 0.3, 0.6

DISCLAIMER = "研究原型，非医疗器械，不可用于临床决策。"
