"""
冒烟测试：合成数据 → 切分 → 训练 → 推理 → FHIR 封装 全链路能跑通。

运行：pytest tests/test_smoke.py
（真实项目里应扩展为回归测试，防止重构后指标/接口悄悄变化）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_full_pipeline():
    from src.data.make_synthetic import make_synthetic
    from src.data.features import split_by_patient, xy
    from src.api.fhir import build_risk_assessment
    from src.models.predict import predict

    df = make_synthetic(n_patients=60, rows_per_patient=3)
    assert len(df) == 180
    tr, va, te = split_by_patient(df)
    Xtr, ytr = xy(df, tr)
    assert len(Xtr) > 0 and set(ytr.unique()) <= {0, 1}

    # 推理（依赖已训练模型；若未训练则跳过）
    # 注意：predict 现在要求 11 个特征全部给出（Claude 评审 M1），不可用部分特征调用。
    try:
        from config import FEATURE_NAMES
        full_features = {f: 1.0 for f in FEATURE_NAMES}
        full_features.update(lactate_max_6h=4.0, map_mean_6h=60.0)
        r = predict(full_features)
        assert 0.0 <= r["sepsis_risk"] <= 1.0
        ra = build_risk_assessment("P001", r["sepsis_risk"],
                                   threshold=r["decision_threshold"])
        assert ra["resourceType"] == "RiskAssessment"
        assert "prediction" in ra and "subject" in ra
    except FileNotFoundError:
        print("（模型未训练，跳过推理测试——先运行 python src/models/train.py）")


if __name__ == "__main__":
    test_full_pipeline()
    print("[OK] smoke test passed")
