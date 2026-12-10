"""
SHAP 可解释性：把"模型为什么预警"翻译成临床能读懂的 Top 因子。

设计要点：
  1. TreeExplainer 直接用 predict._load() 返回的**内存中的 model 对象**，
     不经中文路径读文件——绕开 Windows 下 LightGBM C 层的中文路径坑。
  2. top_factors() 供 /predict 与 FHIR basis 共用，实现"解释—依据—接口"一致。
  3. 特征顺序严格按 feature_list.json（经 _load 返回），不靠 dict 顺序碰运气。
  4. TreeExplainer 是精确算法，单样本毫秒级，不需要背景采样（那是
     KernelExplainer 才需要的），所以不会拖慢 API。
  5. shap 列的英文特征名保持与 FHIR basis 完全一致，不在此处翻译成中文。
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import FIGURE_DIR, SEED, DATASET
from src.models.predict import _load, FEATURE_RANGES

# v2（真实数据）：化验未测 = NaN，LightGBM 原生处理；S2 的有限值拦截只挡 Inf，
# 不对 NaN 设限（CARD-10 M-C12）。v1（合成）维持 S2 原样，NaN/Inf 全拒。
_ALLOW_NAN = DATASET == "challenge2019_v2"

# 面向展示的中文名（仅 Streamlit 用；API/FHIR 仍用英文键保证互操作）
FEATURE_LABELS_ZH = {
    "hr_mean_6h": "心率(6h均值)",
    "map_mean_6h": "平均动脉压(6h均值)",
    "spo2_mean_6h": "血氧饱和度(6h均值)",
    "temp_max_6h": "体温(6h最高)",
    "rr_mean_6h": "呼吸频率(6h均值)",
    "lactate_max_6h": "乳酸(6h最高)",
    "wbc_mean_6h": "白细胞(6h均值)",
    "creatinine_mean_6h": "肌酐(6h均值)",
    "urine_output_6h": "尿量(6h)",
    "age": "年龄",
    "gender": "性别",
}

# v2（CARD-10 S-C12a）：34 生理列基础中文名，拼 {winmax→窗口最大值, fill→历史回填}。
# 单一真相源 V2_SENSOR_COLS 在 config；这里只做展示映射，不改互操作的英文键。
_V2_SENSOR_ZH = {
    "HR": "心率", "O2Sat": "血氧饱和度", "Temp": "体温", "SBP": "收缩压",
    "MAP": "平均动脉压", "DBP": "舒张压", "Resp": "呼吸频率", "EtCO2": "呼气末二氧化碳",
    "BaseExcess": "碱基过剩", "HCO3": "碳酸氢根", "FiO2": "吸入氧浓度", "pH": "酸碱度",
    "PaCO2": "动脉二氧化碳分压", "SaO2": "动脉血氧饱和度", "AST": "谷草转氨酶",
    "BUN": "尿素氮", "Alkalinephos": "碱性磷酸酶", "Calcium": "钙",
    "Chloride": "氯", "Creatinine": "肌酐", "Bilirubin_direct": "直接胆红素",
    "Glucose": "血糖", "Lactate": "乳酸", "Magnesium": "镁", "Phosphate": "磷酸盐",
    "Potassium": "钾", "Bilirubin_total": "总胆红素", "TroponinI": "肌钙蛋白I",
    "Hct": "红细胞压积", "Hgb": "血红蛋白", "PTT": "部分凝血活酶时间",
    "WBC": "白细胞", "Fibrinogen": "纤维蛋白原", "Platelets": "血小板",
}
for _col, _zh in _V2_SENSOR_ZH.items():
    FEATURE_LABELS_ZH[f"{_col}_winmax"] = f"{_zh}(6h最大值)"
    FEATURE_LABELS_ZH[f"{_col}_fill"] = f"{_zh}(历史回填)"
FEATURE_LABELS_ZH["Age"] = "年龄"
FEATURE_LABELS_ZH["Gender"] = "性别"


@lru_cache(maxsize=1)
def _explainer():
    """单例：整个进程只建一次 TreeExplainer。

    修复 S3：显式 model_output="raw"，锁定在 log-odds 空间做加性校验，
    不依赖 shap 默认值（若未来默认改成 probability，加性等式会静默失效）。
    """
    model, _, _ = _load()
    return shap.TreeExplainer(model, model_output="raw")


def _base_value() -> float:
    """修复 M1：expected_value 在 shap 0.54 下新实例为 shape (1,) 数组，
    经 shap_values() 后又变成 0-d 标量——float() 只在后者不抛错。
    用 .item() 兼容两种形状，不依赖调用顺序这一未文档化副作用。
    """
    ev = np.asarray(_explainer().expected_value)
    if ev.size != 1:
        raise ValueError(f"expected_value 应为单值，实际 shape={ev.shape}")
    return float(ev.item())


def _ordered_row(features: dict):
    """按 feature_list 顺序构造 (1, n_features) 行，缺失/非数值直接报错。"""
    _, feat_order, _ = _load()
    missing = [f for f in feat_order if f not in features]
    if missing:
        raise ValueError(f"缺失特征：{missing}")
    values = []
    for f in feat_order:
        v = features[f]
        if v is None or isinstance(v, bool):
            raise ValueError(f"特征 {f} 必须是数值，收到 {v!r}")
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"特征 {f} 必须是数值，收到 {v!r}")
        # 修复 S2：拦 Inf（永远非法）；v1 额外拦 NaN，v2 放行 NaN=未测（M-C12）。
        if np.isinf(fv) or (not _ALLOW_NAN and np.isnan(fv)):
            raise ValueError(f"特征 {f} 必须是有限数值，收到 {v!r}")
        values.append(fv)
    return np.array([values]), feat_order


def _positive_class_values(raw) -> np.ndarray:
    """
    统一 SHAP 值形状 → (n_samples, n_features)，取阳性类（风险升高方向）。

    修复 M2：原实现猜 `(n,f,2)` 用 `[..., 1]` 取阳性类，是死代码且危险——
    shap 未来对 LightGBM binary 若返回 list of ndarray `[neg, pos]`，
    `np.asarray` 会得 `(2, n, f)`，`[..., 1]` 取的是**特征轴第 1 列**而非阳性类。
    实测 shap 0.54.1 返回 `(n, f)` 单数组（已是阳性类 log-odds），据此显式归一化。
    """
    # 未来格式：list of ndarray → 第 2 个是阳性类；当前格式：单数组直通。
    values = np.asarray(raw[1] if isinstance(raw, list) else raw)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError(f"SHAP 值形状异常：期望 (n, f)，实际 {values.shape}")
    return values


@lru_cache(maxsize=256)
def _cached_shap_values(row_key: tuple) -> tuple:
    """
    按"已按 feature_list 排序的特征值元组"缓存 SHAP 贡献。

    只缓存昂贵的 TreeExplainer 调用；输入校验（缺失/非法/顺序）仍在缓存外
    每次执行——所以缺失特征永远立即抛错，不会因缓存命中被吞掉。
    """
    row = np.asarray([row_key], dtype=float)
    return tuple(_positive_class_values(_explainer().shap_values(row))[0].tolist())


def top_factors(features: dict, n: int = 3) -> list[dict]:
    """
    返回影响本次预测最大的 n 个特征，按 |SHAP| 降序。

    每项：{"feature", "shap_value", "direction", "label_zh"}
      shap_value  > 0 → direction="increase_risk"（推高风险）
      shap_value  < 0 → direction="decrease_risk"（拉低风险）
    这些 feature 名与 FHIR basis 里的 display 完全同源。
    """
    row, feat_order = _ordered_row(features)
    values = np.asarray(_cached_shap_values(tuple(row[0].tolist())))
    contrib = dict(zip(feat_order, values.tolist()))
    ranked = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:n]
    return [
        {
            "feature": name,
            "shap_value": round(float(v), 5),
            "direction": "increase_risk" if v > 0 else "decrease_risk",
            "label_zh": FEATURE_LABELS_ZH.get(name, name),
        }
        for name, v in ranked
    ]


def explain_prediction(features: dict, n_top: int = 3) -> dict:
    """
    结构化解释出口：把"这一次预测为什么这样"全部塞进一个 dict。

    API / FHIR / Streamlit 共用这一个出口，避免各处各算一套 SHAP 导致口径漂移。
    返回：
      base_value       基线 log-odds（TreeExplainer.expected_value）
      raw_score        模型原始输出 log-odds
      probability      sigmoid(raw_score)，与 predict 的概率一致
      contributions    全部 11 特征 [{feature, shap_value, direction, label_zh}]，
                       按 |SHAP| 降序（top_factors 就是它的前 n_top 个）
      additivity_check {passed, max_error}：base + ΣSHAP == raw_score 的数学校验
      top_factors      前 n_top 个贡献，字段名与 predict/FHIR basis 完全同源
    """
    row, feat_order = _ordered_row(features)
    values = np.asarray(_cached_shap_values(tuple(row[0].tolist())))
    base = _base_value()  # 修复 M1：与调用顺序无关
    model, _, _ = _load()
    model_raw = float(model.predict(row, raw_score=True)[0])

    def _item(name, v):
        return {
            "feature": name,
            "shap_value": round(float(v), 5),
            "direction": "increase_risk" if v > 0 else "decrease_risk",
            "label_zh": FEATURE_LABELS_ZH.get(name, name),
        }

    contrib = [
        _item(name, val)
        for name, val in sorted(
            zip(feat_order, values.tolist()), key=lambda kv: abs(kv[1]), reverse=True
        )
    ]
    # 加性校验：base + ΣSHAP 应等于模型真实 raw_score，容差 0.01（浮点噪声）。
    reconstructed = float(base + values.sum())
    err = abs(reconstructed - model_raw)
    return {
        "base_value": round(base, 5),
        "raw_score": round(model_raw, 5),
        "probability": round(float(1.0 / (1.0 + np.exp(-model_raw))), 4),
        "contributions": contrib,
        "additivity_check": {"passed": bool(err < 0.01), "max_error": round(float(err), 6)},
        "top_factors": contrib[:n_top],
    }


def counterfactual_hint(features: dict, feature: str,
                        prob_threshold: float | None = None) -> dict:
    """
    反事实提示：这个特征要变到多少，预测概率才会跨过阈值（默认决策阈值）。

    修复 M3：二分搜索的前提是单特征响应单调，但模型无 monotone_constraints，
    LightGBM 边际响应可能非单调。故先做 40 点粗扫定位**首个穿越区间**，
    只在该区间内二分——避免"端点跨了却收敛到更远点"或"端点没跨但中间穿了漏报"。
    只动指定特征、其余固定：这是模型响应面的局部探针，不是因果推断。

    修复 S1：参数由易误解的 `target` 改名 `prob_threshold`（明确是概率阈值）。

    返回 {feature, current, needed_value, delta, direction, prob_threshold,
    crossed, boundary_probability}；boundary_probability 是走到端点时的概率，
    即使 crossed=False 也告诉用户"只动这一个特征最多能把风险降到多少"。
    """
    if feature not in features:
        raise ValueError(f"特征 {feature} 不在输入中")
    lo, hi = FEATURE_RANGES[feature]
    cur = float(features[feature])
    thr = float(prob_threshold) if prob_threshold is not None else float(_load()[2])
    from src.models.predict import predict as _predict

    def prob_at(v):
        f = dict(features)
        f[feature] = v
        return _predict(f, with_explanation=False)["sepsis_risk"]

    p_cur = prob_at(cur)
    direction = "decrease" if p_cur >= thr else "increase"
    bound = lo if direction == "decrease" else hi
    p_bound = prob_at(bound)
    crossed = (p_bound < thr) if direction == "decrease" else (p_bound > thr)
    needed = None

    def _is_cross(v):
        pv = prob_at(v)
        return (pv < thr) if direction == "decrease" else (pv > thr)

    if crossed:
        # M3 粗扫：从 cur 到 bound 均匀取 40 点，找**第一个确实跨阈值的格点**。
        # 二分只在"最后一个未跨格点"与"首个跨越格点"之间进行，
        # 把非单调/平台的影响限制在一个网格步长内。
        scan_n = 40
        last_not_cross = cur
        first_cross = None
        for i in range(1, scan_n + 1):
            cand = cur + (bound - cur) * i / scan_n
            if _is_cross(cand):
                first_cross = cand
                break
            last_not_cross = cand
        if first_cross is None:
            # 粗扫未命中但端点判定跨了（格点恰落在平台内）：退化到端点
            needed = round(float(bound), 4)
        else:
            # 在 [last_not_cross, first_cross] 内二分，收敛到"跨阈值的最小移动"；
            # 因 LightGBM 叶子输出有平台，二分中点可能仍在平台内（未跨），
            # 此时向左收缩（保留已跨的右界），最终取右界——它必跨阈值。
            left, right = last_not_cross, first_cross
            for _ in range(30):
                mid = (left + right) / 2.0
                if _is_cross(mid):
                    right = mid  # 已跨，尝试更小移动
                else:
                    left = mid   # 未跨（平台内），右界不动
            needed = round(float(right), 4)
            # round 到 4 位可能恰好退回平台：向 bound 方向补一个极小步
            if not _is_cross(needed):
                step = abs(bound - cur) / (scan_n * 100)
                needed = round(float(right + (-step if direction == "decrease" else step)), 6)

    return {
        "feature": feature,
        "current": round(cur, 4),
        "needed_value": needed,
        "delta": round(needed - cur, 4) if needed is not None else None,
        "direction": direction,
        "prob_threshold": round(thr, 4),
        "crossed": crossed,
        "boundary_probability": round(float(p_bound), 4),
        "note": ("单特征局部响应探针，非因果推断；假设响应在该方向大致单调，"
                 "已做 40 点粗扫降低非单调漏报，真实临床解释仍须人工复核"),
    }


def plot_summary(out_dir: Path = FIGURE_DIR, max_background: int = 200) -> Path:
    """
    全局摘要图（蜂群图）：哪些特征总体上最影响模型。
    背景用合成数据采样 max_background 条——只为解释模型，不产生临床结论。
    """
    from src.data.features import load_data

    _, feat_order, _ = _load()
    df = load_data()
    bg = df[feat_order].sample(n=min(max_background, len(df)), random_state=SEED)
    sv = _positive_class_values(_explainer().shap_values(bg))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure()
    shap.summary_plot(sv, bg, feature_names=feat_order, show=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "shap_summary.png"
    plt.savefig(out, bbox_inches="tight", dpi=120)
    plt.close()
    return out


def plot_waterfall(features: dict, out_dir: Path = FIGURE_DIR) -> Path:
    """单样本瀑布图：这一位患者为什么被判高风险/低风险。"""
    row, feat_order = _ordered_row(features)
    raw = _positive_class_values(_explainer().shap_values(row))[0]
    exp = shap.Explanation(values=raw, base_values=_base_value(),  # 修复 M1
                           data=row[0], feature_names=feat_order)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure()
    shap.plots.waterfall(exp, max_display=len(feat_order), show=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "shap_waterfall.png"
    plt.savefig(out, bbox_inches="tight", dpi=120)
    plt.close()
    return out


if __name__ == "__main__":
    demo = dict(hr_mean_6h=112, map_mean_6h=66, spo2_mean_6h=93,
                temp_max_6h=38.9, rr_mean_6h=24, lactate_max_6h=3.4,
                wbc_mean_6h=15.2, creatinine_mean_6h=1.6,
                urine_output_6h=380, age=72, gender=1)
    for f in top_factors(demo):
        print(f"  {f['feature']:20s} {f['shap_value']:+.5f}  {f['direction']}")
    print("summary 图:", plot_summary())
    print("waterfall 图:", plot_waterfall(demo))
