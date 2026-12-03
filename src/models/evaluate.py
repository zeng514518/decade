"""
严谨评估模块（阶段 2 · CARD-04 本机实现）。

四块内容，全部针对"面试官最爱追问、最能体现医学背景"的部分：
  1. 校准评估：可靠性图(reliability diagram) + Brier 三部分分解
  2. 亚组分析：按 age 分档(<65/>=65)、按 gender 分组，比较 AUROC/AUPRC
  3. 假阳性复盘表：高风险(概率>=阈值)但真阴性的样本，列关键特征与可能原因
  4. 泄漏审计清单：对照 docs/03_ENGINEERING_STANDARDS.md 的规则，
     结构性核验当前 pipeline 有无未来信息/患者级/标签/预处理泄漏

纪律：
  - 只读数据与已训练模型，不修改 train/predict/features 任何代码。
  - 测试集只评估一次；阈值来自验证集（读 threshold.json），此处不重新选阈值。
  - 合成数据 —— 所有指标仅用于管线验证，无临床意义（脚本与产物均显著标注）。
  - 产物落盘：reports/figures/、models/artifacts/eval/（后者新建）。

运行：python src/models/evaluate.py
"""
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss)

from config import (SEED, FEATURE_NAMES, LABEL, SUBJECT, MODEL_PATH,
                    THRESHOLD_PATH, TEST_INDICES_PATH, FIGURE_DIR, ARTIFACT_DIR,
                    DATASET, IS_REAL)
from src.data.features import load_data, split_by_patient, xy
from src.models.predict import MODEL_VERSION

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL_DIR = ARTIFACT_DIR / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)
LOG = logging.getLogger("evaluate")


def _col(df, *candidates):
    """返回第一个存在的列名（v1 用小写 age/gender，v2 用大写 Age/Gender）。"""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"没有一个候选列存在：{candidates}")

if IS_REAL:
    # 真实数据版：指标可写简历，但必须诚实标注"本地患者级切分评估，非官方榜单成绩"。
    _v2_note = " v2 enhanced (70 features + history fill)" if DATASET == "challenge2019_v2" else ""
    _auprc_note = ("AUPRC 低于合成版主要系患病率差异（0.0561 vs 0.1792）与真实数据噪声，非模型退步。"
                   if DATASET == "challenge2019_v2" else
                   "AUPRC 低于合成版系患病率效应，非模型退步。")
    SYNTHETIC_WARNING = (
        f"Challenge 2019{_v2_note}真实数据，本地患者级切分评估（非官方隐藏测试集、非榜单成绩）。"
        f"指标可对外表述，但须注明评估口径；{_auprc_note}"
    )
    # 图标题必须纯 ASCII：matplotlib 默认 DejaVu 无中文字形，中文会刷 warning 且显示成方框。
    _EVAL_TAG = f"Challenge 2019{_v2_note} (local patient-level split)"
else:
    SYNTHETIC_WARNING = (
        "合成数据演示，仅供管线验证，任何指标均无临床意义，不可写进简历结果。"
    )
    _EVAL_TAG = "SYNTHETIC - not clinically meaningful"


# ---------------------------------------------------------------- 模型加载
def resolve_test_indices(df, indices_path=TEST_INDICES_PATH):
    """解析测试集索引（Claude 建议#2 · 复现性防线，2026-11-20）。

    优先级：train 落盘的 test_indices.npy > 回退重切。
      - 索引存在且与当前 df 兼容 → 直接复用，保证评估的是训练时那个测试集；
      - 索引不存在 → 回退 split_by_patient 并 WARN（明确告知"测试集只评估一次"纪律被破）；
      - 索引长度/越界与当前 df 不符 → 抛 ValueError，绝不静默重切（数据变了要显式处理）。

    返回 (np.ndarray 索引, str 来源标记)。
    """
    p = Path(indices_path)
    if p.exists():
        idx = np.load(p)
        n = len(df)
        if idx.ndim != 1 or len(idx) == 0:
            raise ValueError(f"落盘测试索引为空或维度异常：shape={idx.shape}")
        if int(idx.min()) < 0 or int(idx.max()) >= n:
            raise ValueError(
                f"落盘测试索引与当前数据不符：索引范围 [{idx.min()},{idx.max()}]，"
                f"当前数据 {n} 行。数据可能已重生成——请重跑 train.py 重建索引，"
                "不要静默重切（守住测试集只评估一次）。"
            )
        return idx.astype(int), "saved:test_indices.npy"
    LOG.warning(
        "未找到落盘测试索引 %s，回退 split_by_patient 重切。警告：若数据已重生成或 "
        "SEED 变动，本次评估的测试集可能与训练时不同，违反'测试集只评估一次'。请重跑 train.py。",
        p,
    )
    _, _, te = split_by_patient(df)
    return te, "fallback:split_by_patient"


def load_model_and_proba():
    """加载已训练模型，复用 train 落盘的测试集索引，返回概率/标签/来源标记。

    走 ASCII 临时路径中转，绕开 Windows 中文路径坑（与 predict.py 一致）。
    """
    df = load_data()
    te, index_source = resolve_test_indices(df)
    Xte, yte = xy(df, te)

    with tempfile.TemporaryDirectory() as _tmp:
        tmp = Path(_tmp) / "model.txt"
        shutil.copyfile(MODEL_PATH, tmp)
        model = lgb.Booster(model_file=str(tmp))
    proba = model.predict(Xte[FEATURE_NAMES])

    thr_meta = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    thr = float(thr_meta["threshold"])
    test_df = df.iloc[te].reset_index(drop=True)
    return test_df, np.asarray(proba), np.asarray(yte), float(thr), index_source, thr_meta


# ---------------------------------------------------------------- 1. 校准
def _bin_index(p, n_bins=10):
    """共用的等宽分箱逻辑（Claude 建议#5）：calibration_table 与 brier_decomposition
    共用，避免两处各写一份 np.linspace/range(10) 日后改一处忘另一处。"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1), edges


def _require_nonempty(y, fn_name):
    """空输入守卫（Claude 建议#7）：库函数收到空集时显式报错，不返回 NaN 诱导误读。"""
    if len(y) == 0:
        raise ValueError(f"{fn_name} 收到空输入（len(y)=0）；评估数据为空，请检查上游。")


def calibration_table(y, p, n_bins=10):
    """等宽分箱可靠性表：每箱的样本数、平均预测、实际阳性率。"""
    _require_nonempty(y, "calibration_table")
    idx, edges = _bin_index(p, n_bins)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        # 2026-11-19 修复（Claude CARD-04 建议#4）：p=1.0 经 clip 落入末箱，
        # 标签必须是闭区间 [0.9,1.0]，否则图例会排除这个真实存在的端点。
        label = (f"[{edges[b]:.1f},{edges[b+1]:.1f}]" if b == n_bins - 1
                 else f"[{edges[b]:.1f},{edges[b+1]:.1f})")
        rows.append({
            "bin": label,
            "n": int(m.sum()),
            "mean_pred": round(float(p[m].mean()), 4),
            "obs_rate": round(float(y[m].mean()), 4),
            "gap": round(float(p[m].mean() - y[m].mean()), 4),
        })
    return pd.DataFrame(rows)


def brier_decomposition(y, p, n_bins=10):
    """Brier 三部分分解：BS = RELIABILITY - RESOLUTION + UNCERTAINTY。

    RELIABILITY  可靠性项(越小越好)：预测与观测频率的偏差
    RESOLUTION   分辨率项(越大越好)：模型输出相对基准率的区分能力
    UNCERTAINTY  不确定性项(固定)：由患病率决定，与模型无关

    n_bins 参数化并与 calibration_table 共用 _bin_index（Claude 建议#5）。
    """
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    _require_nonempty(y, "brier_decomposition")
    n = len(y)
    base = y.mean()
    # 用与可靠性图一致的分箱估计条件阳性率（共用分箱逻辑）
    idx, _ = _bin_index(p, n_bins)
    bin_rate = np.zeros_like(p)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            bin_rate[m] = y[m].mean()
        else:
            bin_rate[m] = base

    bs = float(np.mean((p - y) ** 2))
    # 2026-11-19 修复（Claude CARD-04 重要#2）：
    # 原实现用逐样本版 E[(p - o_k)^2]，混进箱内预测方差，与可靠性图/文档口径不一致
    # （实测 0.0109 vs 0.0105）。现统一 Murphy 版 REL = Σ_k n_k/N (p̄_k - o_k)²。
    reliability = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            n_k = int(m.sum())
            reliability += (n_k / n) * (p[m].mean() - y[m].mean()) ** 2
    reliability = float(reliability)
    resolution = float(np.mean((bin_rate - base) ** 2))  # = Σ n_k/N (o_k - base)^2
    uncertainty = float(base * (1 - base))
    # 分箱估计下 BS = REL - RES + UNC + 箱内预测方差；该方差即 recon_check 残差，
    # 属分箱近似的固有现象，诚实记录而不是抹平（见 REVIEW_EVAL.md）。
    return {
        "BS": round(bs, 4),
        "reliability": round(reliability, 4),
        "resolution": round(resolution, 4),
        "uncertainty": round(uncertainty, 4),
        "recon_check": round(reliability - resolution + uncertainty, 4),
        "prevalence": round(float(base), 4),
    }


def _wilson_ci(k, n, z=1.96):
    """二项比例的 Wilson 95% 置信区间（Claude 重要#4，2026-11-20）。

    小样本下比正态近似稳：n=4、观测率 0.75 时区间接近 [0.30, 0.99]，
    一眼看出"这个点不可信"。
    """
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def plot_reliability(y, p, out_png):
    """可靠性图：完美校准沿对角线；点大小∝n，附 Wilson 95% CI 误差棒。"""
    tbl = calibration_table(y, p, n_bins=10)
    plt.figure(figsize=(6.5, 5))
    plt.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    # 点大小 ∝ 样本数；误差棒 = 每个箱 obs_rate 的 Wilson CI。
    sizes = 20 + 6 * tbl["n"].to_numpy()
    for _, r in tbl.iterrows():
        k = int(round(r["obs_rate"] * r["n"]))
        lo, hi = _wilson_ci(k, int(r["n"]))
        plt.errorbar(r["mean_pred"], r["obs_rate"],
                     yerr=[[r["obs_rate"] - lo], [hi - r["obs_rate"]]],
                     fmt="o", color="#c0392b", ecolor="#7f8c8d",
                     elinewidth=1, capsize=2,
                     markersize=np.sqrt(20 + 6 * r["n"]), alpha=0.85)
    plt.plot(tbl["mean_pred"], tbl["obs_rate"], "-", color="#c0392b", lw=1, alpha=0.5)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraction positive")
    # 图标题用英文：本机 matplotlib 默认 DejaVu 字体无中文字形，中文会刷 warning 且显示成方框。
    # 中文警示保留在 CSV/JSON/文档中（UTF-8 无此问题）。
    plt.title(f"Reliability diagram ({_EVAL_TAG})")
    plt.legend(["perfect calibration", "model (test) · Wilson 95% CI · size∝n; n<10 unreliable"],
               loc="upper left", fontsize=7)
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close()


# ---------------------------------------------------------------- 2. 亚组
def _bootstrap_auc_ci(yy, pp, n_boot=1000, seed=SEED):
    """AUROC 的 bootstrap 95% 百分位 CI（Claude 重要#3，2026-11-20）。

    固定 seed 保证产物可复现；小样本组照样给 CI（区间会更宽，本身就是
    "该组估计不稳"的信号）。单类别/空组无法算 AUROC → 返回 None。
    """
    if len(yy) == 0 or len(np.unique(yy)) < 2:
        return None
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(yy), len(yy))
        yb, pb = yy[pick], pp[pick]
        if len(np.unique(yb)) < 2:
            continue  # 重采样碰巧单类别，跳过
        aucs.append(roc_auc_score(yb, pb))
    if not aucs:
        return None
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def subgroup_analysis(df, y, p, thr):
    """按 age 分档、gender 分组报告 AUROC/AUPRC/Brier/阳性率/报警率。

    分组维度来自 docs/03 的 3.4 节（年龄<65/>=65、性别）。
    样本过少的组标注 n 并照常报告，不隐藏。
    每个 AUROC 附 bootstrap 95% CI（固定 SEED，1000 次）——裸露点估计会在
    毫无真实差异的维度上"造出"差异（合成数据 gender 组就是活例子，见文档）。
    """
    _require_nonempty(y, "subgroup_analysis")
    d = df.copy()
    d["_p"] = p
    d["_y"] = y

    age_col = _col(d, "age", "Age")
    gender_col = _col(d, "gender", "Gender")
    specs = [
        ("age_<65", d[age_col] < 65),
        ("age_>=65", d[age_col] >= 65),
        ("gender_0", d[gender_col] == 0),
        ("gender_1", d[gender_col] == 1),
    ]
    # 2026-11-19 修复（Claude CARD-04 建议#6）：NaN 在 <65 和 >=65 两个
    # 比较里都为 False，会两不靠地被静默漏掉。只有确实存在缺失时才追加
    # "unknown" 行，保证该维度覆盖全部样本，同时不改变无缺失时的报告结构。
    if d[age_col].isna().any():
        specs.append(("age_unknown", d[age_col].isna()))
    if d[gender_col].isna().any():
        specs.append(("gender_unknown", d[gender_col].isna()))

    rows = []
    for name, mask in specs:
        sub = d[mask]
        yy = sub["_y"].to_numpy()
        pp = sub["_p"].to_numpy()
        if len(sub) == 0 or len(np.unique(yy)) < 2:
            rows.append({
                "subgroup": name, "n": len(sub), "prevalence": round(float(yy.mean()), 4) if len(yy) else None,
                "AUROC": None, "AUROC_CI": None, "AUPRC": None,
                "Brier": round(brier_score_loss(yy, pp), 4) if len(yy) else None,
                "alarm_rate@thr": round(float((pp >= thr).mean()), 4) if len(yy) else None,
                "note": "样本不足或单类别，AUROC/AUPRC 不可计算",
            })
            continue
        auc = roc_auc_score(yy, pp)
        rows.append({
            "subgroup": name,
            "n": int(len(sub)),
            "prevalence": round(float(yy.mean()), 4),
            "AUROC": round(float(auc), 4),
            "AUROC_CI": str(_bootstrap_auc_ci(yy, pp)),  # "[lo, hi]"，小样本区间更宽=不稳
            "AUPRC": round(average_precision_score(yy, pp), 4),
            "Brier": round(brier_score_loss(yy, pp), 4),
            "alarm_rate@thr": round(float((pp >= thr).mean()), 4),
            "note": "n<30 时 CI 仅供参考" if len(sub) < 30 else "",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. 假阳性
def false_positive_review(df, y, p, thr, top_n=10):
    """假阳性复盘表：概率>=阈值但真阴性。

    按预测概率降序取 top_n，列出关键特征，并给出"可能原因"的启发式标注。
    注意：合成数据下的"原因"只是管线演示，真实临床需逐例人工复核。
    """
    d = df.copy()
    d["_p"] = p
    d["_y"] = y
    fp = d[(d["_p"] >= thr) & (d["_y"] == 0)].sort_values("_p", ascending=False)

    # v1（小写 6h 聚合名）→ v2（大写列）的启发式列名映射。
    # 【S-C12a 已修 · 2026-12-03 栖迟拍板真修】v2 有两类统计量不同的列：
    #   *_winmax = 观察窗内实测最大值；*_fill = 历史回填后的窗口均值。
    # 8 条里 6 条是 v1 的 *_mean_6h（均值型），映射到 *_fill 语义对得上；
    # lactate / temp 两条是 v1 的 *_max_6h（最大值型），已改配 *_winmax，
    # 用"最大值界值"卡"最大值"→ 语义对齐（此前误配 *_fill 命中偏保守）。
    # 界值本身是 SOFA/SIRS 临床标准、不改动；v1 分支列名优先逻辑不变。
    # v2 分支回归测试见 tests/test_evaluate.py::test_v2_max_rules_use_winmax。
    # 该修复只影响假阳性复盘表的启发式打标列选择，主结果四数字 / 测试集 5866 例零改动。
    # 缺失规则自动跳过。
    reason_rules = [
        ("lactate_max_6h", "Lactate_winmax", 2.0, ">=", "乳酸偏高"),
        ("map_mean_6h", "MAP_fill", 70, "<=", "低血压"),
        ("spo2_mean_6h", "O2Sat_fill", 94, "<=", "低氧"),
        ("rr_mean_6h", "Resp_fill", 22, ">=", "呼吸急促"),
        ("temp_max_6h", "Temp_winmax", 38.3, ">=", "发热"),
        ("hr_mean_6h", "HR_fill", 105, ">=", "心动过速"),
        ("wbc_mean_6h", "WBC_fill", 14, ">=", "白细胞升高"),
        ("creatinine_mean_6h", "Creatinine_fill", 1.5, ">=", "肌酐升高"),
    ]

    def guess_reason(row):
        # 阈值出处（Claude 建议#3，2026-11-20）：SOFA/SIRS 为标准界值，其余自定义。
        # 只是打标启发式，非临床判断；v1/v2 列名不同，取存在的那个，NaN 跳过。
        reasons = []
        for v1col, v2col, bound, op, label in reason_rules:
            col = v1col if v1col in row.index else (v2col if v2col in row.index else None)
            if col is None or pd.isna(row[col]):
                continue
            hit = (row[col] >= bound) if op == ">=" else (row[col] <= bound)
            if hit:
                reasons.append(label)
        return "；".join(reasons) if reasons else "指标不典型，需人工复核标签或噪声"

    # 复盘表只列核心生理列（v1 11 列 / v2 取有界值规则的那些列），不铺开全部 70 特征。
    core = [c for c, _, _, _, _ in reason_rules if c in fp.columns]
    core = core or [c for _, c, _, _, _ in reason_rules if c in fp.columns]
    keep = ["_p", SUBJECT] + core
    out = fp[keep].head(top_n).copy()
    # 措辞改为"假设，待人工复核"（Claude 建议#3）：明确这不是临床结论，
    # 真实数据阶段须按工程规范 §4.2 随机抽 30~50 例逐例回看病历（PHI 红线：该 CSV 不可外传）。
    # 空表时 apply 返回 float 空 Series，字符串拼接会报 UFuncTypeError——显式跳过（漏测路径④）。
    reasons = out.apply(guess_reason, axis=1) if len(out) else pd.Series(dtype=str)
    out.insert(0, "possible_reason", "[假设，待人工复核] " + reasons)
    out = out.rename(columns={"_p": "predicted_risk", SUBJECT: "subject_id"})
    out["predicted_risk"] = out["predicted_risk"].map(lambda v: round(float(v), 4))
    return out.reset_index(drop=True), int(len(fp))


# ---------------------------------------------------------------- 4. 泄漏审计
# 每条 = (规则, 项目依据文件, 期望的关键字证据, 说明)
LEAKAGE_RULES = [
    ("患者级切分，防同患者跨集合",
     "src/data/features.py", ["GroupShuffleSplit", "_assert_no_overlap", SUBJECT],
     "按 subject_id 分组切分并断言无重叠"),
    ("特征窗口右端点锁死在 t，不用未来信息",
     "src/data/load_mimic.py", ["Timedelta(hours=6)", "charttime"],
     "聚合窗口 [t-6h, t]，不越过索引时刻"),
    ("标签独立推导，不把确诊/ICD 码当特征",
     "src/data/load_mimic.py", ["assign_labels", "sepsis3", "onset_time"],
     "标签用 sepsis3/onset，且 assign_labels 保留阳性窗口"),
    ("阳性样本不被排除规则删光（ChatGPT 发现的 bug）",
     "src/data/load_mimic.py", ["after_onset", "t >= onset", "onset > t", "PREDICTION_HORIZON"],
     "排除规则只剔除 t>=onset，阳性窗口 onset∈(t,t+6h] 保留"),
    ("预处理只在 train 上 fit，不先在全量做",
     "src/models/train.py", ["lgb.Dataset", "dvalid", "reference=dtrain"],
     "无全量标准化/填充；LightGBM 直接用原始特征"),
    ("不用 SMOTE 造生理上不合理的样本",
     "docs/03_ENGINEERING_STANDARDS.md", ["SMOTE", "不推荐"],
     "工程规范明确不推荐 SMOTE"),
    ("阈值只在验证集上定，测试集只评估一次",
     "src/models/train.py", ["pick_threshold(yva", "selected_on", "validation"],
     "阈值锚定验证集，测试集不参与选择"),
    ("不用重采样扭曲概率（保留原生概率以便校准）",
     "config.py", ["objective=\"binary\""],
     "二分类原生概率；objective 定义在 config.MODEL_PARAMS，未设 scale_pos_weight"),
    # ↓ Claude 重要#5（2026-11-20）：补全工程规范遗漏的 4 条审计维度。
    #   前 3 条审计"规范是否明确声明该红线"（PASS=已声明并在文档/代码留痕，
    #   运行时核验仍属阶段 1）；第 4 条当前确实未满足，显式 FAIL 并接受。
    ("时间外部验证（按年份早/晚切分）红线已声明",
     "docs/03_ENGINEERING_STANDARDS.md", ["时间外部验证", "按年份划分"],
     "规范 §1.3 要求按年份早训练晚测试；合成数据无年份字段，实测留待真实数据"),
    ("选择偏倚/早期死亡偏乐观红线已声明",
     "docs/03_ENGINEERING_STANDARDS.md", ["选择偏倚", "早期死亡"],
     "规范 §1.1 列明剔除早死亡/早出院会偏乐观；grid 起点 intime+6h，删失核验待真实数据"),
    ("lead time：onset 后报警不算真阳性红线已声明",
     "docs/03_ENGINEERING_STANDARDS.md", ["onset 之后的报警绝不能算真阳性"],
     "规范 §3.3 关键纪律；assign_labels 已剔除 t>=onset 窗口，有效预警@lead≥6h 待真实数据"),
    ("标签推导 SQL 单独成文件（§1.3.5）",
     "sql/label_onset.sql", ["Sepsis-3", "sofa"],
     "当前 SQL 内联在 load_mimic.py::_onset_query，未单独成文件——显式 FAIL 并接受，阶段 1 抽取"),
]

LEAKAGE_AUDIT_METHOD = "关键字命中，非运行时证明（PASS≠逻辑正确）"


def leakage_audit(root: Path):
    """结构性核验：读源码文本，逐条检查关键规则是否落地。

    这是静态检查（grep 式），不是运行时证明——结论里会诚实说明局限。
    """
    rows = []
    for rule, relpath, evidences, note in LEAKAGE_RULES:
        f = root / relpath
        text = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
        found = [e for e in evidences if e in text]
        status = "PASS" if len(found) == len(evidences) else ("PARTIAL" if found else "MISSING")
        rows.append({
            "rule": rule,
            "file": relpath,
            "status": status,
            "method": LEAKAGE_AUDIT_METHOD,  # 显著标注：PASS 只是关键字命中，不是运行时证明
            "evidence_found": ", ".join(found) if found else "（无）",
            "expectation": ", ".join(evidences),
            "note": note,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    print("=" * 70)
    print(f"严谨评估（{DATASET}）：{SYNTHETIC_WARNING}")
    print("=" * 70)

    test_df, p, y, thr, index_source, thr_meta = load_model_and_proba()
    print(f"测试集 n={len(y)} 阳性率={y.mean():.4f} 阈值={thr:.4f}")
    print(f"测试集索引来源：{index_source}")

    # 1) 校准
    tbl = calibration_table(y, p, n_bins=10)
    brier = brier_decomposition(y, p)
    tbl.to_csv(EVAL_DIR / "calibration_table.csv", index=False, encoding="utf-8-sig")
    plot_reliability(y, p, FIGURE_DIR / "reliability.png")
    print("\n[校准] Brier 分解：", brier)

    # 2) 亚组
    sub = subgroup_analysis(test_df, y, p, thr)
    sub.to_csv(EVAL_DIR / "subgroup_metrics.csv", index=False, encoding="utf-8-sig")
    print("\n[亚组分析]")
    print(sub.to_string(index=False))

    # 3) 假阳性
    fp, fp_total = false_positive_review(test_df, y, p, thr, top_n=10)
    fp.to_csv(EVAL_DIR / "false_positive_review.csv", index=False, encoding="utf-8-sig")
    print(f"\n[假阳性复盘] 高风险但阴性样本共 {fp_total} 例（表内列前 {len(fp)} 例）")

    # 4) 泄漏审计
    root = Path(__file__).resolve().parents[2]
    audit = leakage_audit(root)
    audit.to_csv(EVAL_DIR / "leakage_audit.csv", index=False, encoding="utf-8-sig")
    print("\n[泄漏审计]")
    print(audit[["rule", "status"]].to_string(index=False))

    # 汇总 JSON
    summary = {
        "dataset": DATASET,
        "warning": SYNTHETIC_WARNING,
        "n_test": int(len(y)),
        "prevalence": round(float(y.mean()), 4),
        "threshold": round(float(thr), 4),
        "AUROC": round(roc_auc_score(y, p), 4),
        "AUPRC": round(average_precision_score(y, p), 4),
        "Brier": round(brier_score_loss(y, p), 4),
        "brier_decomposition": brier,
        # 建议#1（阈值口径透出）：证明 threshold 不是拍脑袋，附选择口径与验证集指标。
        "threshold_selection": {
            "selected_on": thr_meta.get("selected_on"),
            "rule": thr_meta.get("rule"),
            "seed": thr_meta.get("seed"),
            "validation_sensitivity": thr_meta.get("validation_sensitivity"),
            "validation_precision": thr_meta.get("validation_precision"),
            "validation_n": thr_meta.get("validation_n"),
        },
        "false_positive_total": fp_total,
        "leakage_audit": audit["status"].value_counts().to_dict(),
        "test_index_source": index_source,  # 复现性：证明评估用的是 train 那一个测试集
        "model_version": MODEL_VERSION,
        "seed": SEED,
    }
    (EVAL_DIR / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[OK] 评估产物已落盘：")
    print(f"  {EVAL_DIR}")
    print(f"  {FIGURE_DIR / 'reliability.png'}")


if __name__ == "__main__":
    main()
