"""
严谨评估模块的单元测试（阶段 2）。

不依赖模型和真实数据，用构造数据验证四块逻辑的数学正确性：
  - Brier 分解的加性恒等式与边界
  - 校准表分箱正确性
  - 亚组分析的分组与指标计算
  - 假阳性判定逻辑（高概率但真阴性）
  - 泄漏审计的规则匹配（全 PASS）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.evaluate import (
    brier_decomposition, calibration_table, subgroup_analysis,
    false_positive_review, leakage_audit, FEATURE_NAMES, SUBJECT, LABEL,
)


class TestBrierDecomposition:
    def test_additive_identity(self):
        """BS ≈ RELIABILITY - RESOLUTION + UNCERTAINTY（分箱估计允许小残差）。"""
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 500)
        p = np.clip(rng.normal(y.mean(), 0.15, 500), 0, 1)
        b = brier_decomposition(y, p)
        assert abs(b["recon_check"] - b["BS"]) < 0.02, b

    def test_perfect_prediction_zero_brier(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.0, 1.0, 1.0])
        b = brier_decomposition(y, p)
        assert b["BS"] == 0.0
        assert b["reliability"] == 0.0

    def test_uncertainty_equals_prevalence_term(self):
        y = np.array([1] * 25 + [0] * 75)  # 患病率 0.25
        b = brier_decomposition(y, np.full(100, 0.25))
        assert b["uncertainty"] == 0.1875  # 0.25*0.75
        assert b["prevalence"] == 0.25

    # 漏测路径①（Claude §4）：可靠性项定义必须与 Murphy 手算一致（而非逐样本版）。
    def test_reliability_is_murphy_not_per_sample(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        p = np.array([0.51, 0.55, 0.59, 0.61, 0.65, 0.69])  # 箱内散布非零
        b = brier_decomposition(y, p)
        murphy = (3 / 6) * (0.55 - 0) ** 2 + (3 / 6) * (0.65 - 1) ** 2
        assert abs(b["reliability"] - murphy) < 1e-9

    # 漏测路径②：空输入/单类别显式抛错（建议#7）。
    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="空输入"):
            brier_decomposition(np.array([]), np.array([]))
        with pytest.raises(ValueError, match="空输入"):
            calibration_table(np.array([]), np.array([]))
        with pytest.raises(ValueError, match="空输入"):
            subgroup_analysis(pd.DataFrame({"age": [], "gender": []}),
                              np.array([]), np.array([]), thr=0.5)

    def test_single_class_subgroup_no_auc(self):
        df = pd.DataFrame({"age": [50, 55], "gender": [0, 0]})
        res = subgroup_analysis(df, np.array([0, 0]), np.array([0.2, 0.3]), thr=0.5)
        assert (res["AUROC"].isna()).all()  # 单类别组 AUROC 不可算，列必为 NaN


class TestCalibrationTable:
    def test_counts_sum_to_n(self):
        y = np.array([0, 1, 0, 1, 1])
        p = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        tbl = calibration_table(y, p, n_bins=5)
        assert tbl["n"].sum() == len(y)
        assert all(tbl["mean_pred"] <= 1.0)

    def test_gap_is_pred_minus_obs(self):
        y = np.array([0, 1])
        p = np.array([0.2, 0.8])
        tbl = calibration_table(y, p, n_bins=2)
        assert np.allclose(tbl["gap"], tbl["mean_pred"] - tbl["obs_rate"])

    # 漏测路径③（Claude §4）：概率恰好 0.0/1.0 的 digitize/clip 边界。
    def test_probability_endpoints(self):
        y = np.array([0, 1])
        p = np.array([0.0, 1.0])
        tbl = calibration_table(y, p, n_bins=10)
        assert tbl["n"].sum() == 2
        assert "1.0]" in tbl.iloc[-1]["bin"]  # p=1.0 落入闭区间末箱


class TestSubgroupAnalysis:
    def test_split_by_age_and_gender(self):
        n = 80
        df = pd.DataFrame({
            "age": np.tile([50, 70], n // 2),
            "gender": np.repeat([0, 1], n // 2),
            SUBJECT: np.arange(n),
        })
        y = np.random.default_rng(1).integers(0, 2, n)
        p = np.random.default_rng(2).uniform(0, 1, n)
        res = subgroup_analysis(df, y, p, thr=0.5)
        names = set(res["subgroup"])
        assert names == {"age_<65", "age_>=65", "gender_0", "gender_1"}
        assert res["n"].sum() == 2 * n  # 每个样本在两个维度各出现一次
        assert all(0 <= a <= 1 for a in res["AUROC"] if a is not None)
        assert "AUROC_CI" in res.columns  # 重要#3：每个 AUROC 附 95% CI

    # 漏测路径⑤（Claude §4）：gender NaN 也要被 unknown 组覆盖，不两不靠漏样本。
    def test_nan_gender_partitioned(self):
        df = pd.DataFrame({
            "age": [50.0, 60.0, 70.0],
            "gender": [0, np.nan, 1],
        })
        y = np.array([0, 1, 0])
        p = np.array([0.1, 0.6, 0.2])
        res = subgroup_analysis(df, y, p, thr=0.5)
        g_rows = res[res["subgroup"].str.startswith("gender_")]
        assert g_rows["n"].sum() == len(y)  # NaN 落入 gender_unknown，和=3
        assert "gender_unknown" in set(g_rows["subgroup"])


class TestFalsePositiveReview:
    def test_only_high_risk_true_negative(self):
        df = pd.DataFrame({SUBJECT: range(4)})
        for f in FEATURE_NAMES:
            df[f] = 1.0
        y = np.array([0, 0, 1, 1])
        p = np.array([0.9, 0.2, 0.8, 0.3])  # 只有第0个是 FP（高风险+阴性）
        fp, total = false_positive_review(df, y, p, thr=0.5, top_n=10)
        assert total == 1
        assert len(fp) == 1
        assert fp.iloc[0]["subject_id"] == 0

    def test_reason_is_string(self):
        df = pd.DataFrame({SUBJECT: [1]})
        for f in FEATURE_NAMES:
            df[f] = 1.0
        fp, _ = false_positive_review(df, np.array([0]), np.array([0.9]), thr=0.5)
        assert isinstance(fp.iloc[0]["possible_reason"], str)
        assert "假设，待人工复核" in fp.iloc[0]["possible_reason"]

    # 漏测路径④（Claude §4）：无假阳性时返回空表 + total=0。
    def test_zero_false_positives(self):
        df = pd.DataFrame({SUBJECT: [1, 2]})
        for f in FEATURE_NAMES:
            df[f] = 1.0
        fp, total = false_positive_review(df, np.array([1, 1]), np.array([0.9, 0.8]), thr=0.5)
        assert total == 0 and fp.empty

    # S-C12a（2026-12-03 栖迟拍板真修）：v2 的 *_max_6h 两条规则必须配 *_winmax，
    # 不再误配 *_fill。构造只有 v2 列名的行（无 v1 列），令 winmax 命中而 fill 不命中，
    # 若仍读 fill 则打标不会出现 → 断言证明走的是 winmax 分支。
    def test_v2_max_rules_use_winmax(self):
        import sys as _sys
        from pathlib import Path as _Path
        _ROOT = _Path(__file__).resolve().parents[1]
        if str(_ROOT) not in _sys.path:
            _sys.path.insert(0, str(_ROOT))
        from config import V2_FEATURE_NAMES
        df = pd.DataFrame({SUBJECT: [1]})
        for f in V2_FEATURE_NAMES:
            df[f] = 0.0
        row = df.iloc[0]
        # winmax 命中（乳酸≥2.0、体温≥38.3），fill 保持低值（不应被读）
        row["Lactate_winmax"] = 2.5
        row["Lactate_fill"] = 1.0
        row["Temp_winmax"] = 39.0
        row["Temp_fill"] = 37.0
        df.iloc[0] = row
        fp, total = false_positive_review(df, np.array([0]), np.array([0.9]), thr=0.5)
        reason = fp.iloc[0]["possible_reason"]
        assert "乳酸偏高" in reason and "发热" in reason, (
            f"v2 最大值规则应读 *_winmax 命中，实际打标={reason!r}"
        )


class TestLeakageAudit:
    # Claude 重要#5（2026-11-20）：新增"标签 SQL 单独成文件"一条，当前内联未满足，
    # 已显式接受为 FAIL；其余 11 条必须 PASS。此例外在文档 DECISIONS §10 登记。
    ACCEPTED_FAIL = "标签推导 SQL 单独成文件"

    def test_all_rules_pass_except_accepted_fail(self):
        audit = leakage_audit(ROOT)
        bad = audit[audit["status"] != "PASS"]
        unexpected = bad[~bad["rule"].str.contains(self.ACCEPTED_FAIL)]
        assert unexpected.empty, (
            f"出现未声明接受的 FAIL/PARTIAL：\n{unexpected.to_dict('records')}"
        )
        # 接受的这条必须确实是 MISSING（不是静默漏测）
        accepted = bad[bad["rule"].str.contains(self.ACCEPTED_FAIL)]
        assert len(accepted) == 1 and accepted.iloc[0]["status"] == "MISSING"

    def test_audit_has_method_column(self):
        """PASS 必须显著标注'关键字命中，非运行时证明'，避免被误读为运行时保证。"""
        audit = leakage_audit(ROOT)
        assert "method" in audit.columns
        assert all("非运行时证明" in str(m) for m in audit["method"])

    def test_covers_key_rules(self):
        audit = leakage_audit(ROOT)
        rules = " ".join(audit["rule"])
        for kw in ["患者级切分", "未来信息", "SMOTE", "阈值只在验证集", "阳性样本"]:
            assert kw in rules


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
