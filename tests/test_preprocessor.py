"""
전처리 모듈 단위 테스트

파생 피처 생성 정확성, NaN/Inf 방지, ZeroDivision 방어,
학습/추론 일관성을 검증한다.
"""

import numpy as np
import pandas as pd
import pytest

from scoring.ml.preprocessor import preprocess


def _make_sample_df(overrides=None, include_target=True):
    """테스트용 샘플 DataFrame을 생성한다."""
    data = {
        "age": 35,
        "income": 50000.0,
        "employment_years": 5,
        "loan_amount": 10000.0,
        "loan_term": 36,
        "credit_history_length": 10,
        "late_payment_count": 0,
    }
    if include_target:
        data["default"] = 0
    if overrides:
        data.update(overrides)
    return pd.DataFrame([data])


class TestDerivedFeatures:
    """파생 피처 생성 정확성 테스트"""

    def test_debt_to_income_ratio(self):
        df = _make_sample_df()
        result = preprocess(df, is_train=True)
        expected = 10000.0 / 50000.0
        assert abs(result["debt_to_income_ratio"].iloc[0] - expected) < 0.01

    def test_monthly_payment_ratio(self):
        df = _make_sample_df()
        result = preprocess(df, is_train=True)
        monthly_payment = 10000.0 / 36
        monthly_income = 50000.0 / 12
        expected = monthly_payment / monthly_income
        assert abs(result["monthly_payment_ratio"].iloc[0] - expected) < 0.01

    def test_credit_age_ratio(self):
        df = _make_sample_df()
        result = preprocess(df, is_train=True)
        expected = 10.0 / 35.0
        assert abs(result["credit_age_ratio"].iloc[0] - expected) < 0.01

    def test_late_payment_rate_normal(self):
        df = _make_sample_df({"late_payment_count": 2, "credit_history_length": 10})
        result = preprocess(df, is_train=True)
        expected = 2.0 / 10.0
        assert abs(result["late_payment_rate"].iloc[0] - expected) < 0.01

    def test_employment_stability(self):
        df = _make_sample_df()
        result = preprocess(df, is_train=True)
        expected = 5.0 / (35 - 18)
        assert abs(result["employment_stability"].iloc[0] - expected) < 0.01

    def test_loan_intensity(self):
        df = _make_sample_df()
        result = preprocess(df, is_train=True)
        expected = 10000.0 / 36
        assert abs(result["loan_intensity"].iloc[0] - expected) < 1.0

    def test_all_derived_features_present(self):
        df = _make_sample_df()
        result = preprocess(df, is_train=True)
        expected_cols = [
            "debt_to_income_ratio",
            "monthly_payment_ratio",
            "credit_age_ratio",
            "late_payment_rate",
            "employment_stability",
            "loan_intensity",
        ]
        for col in expected_cols:
            assert col in result.columns, f"파생 피처 '{col}'이 누락됨"


class TestZeroDivisionDefense:
    """ZeroDivision 방어 테스트"""

    def test_age_18_employment_stability(self):
        """age=18이면 max(18-18, 1)=1로 ZeroDivision 방지"""
        df = _make_sample_df({"age": 18, "employment_years": 0})
        result = preprocess(df, is_train=True)
        assert np.isfinite(result["employment_stability"].iloc[0])

    def test_credit_history_length_zero_late_payment_rate(self):
        """credit_history_length=0이면 late_payment_count 값 그대로 사용"""
        df = _make_sample_df({"credit_history_length": 0, "late_payment_count": 3})
        result = preprocess(df, is_train=True)
        # late_payment_rate = late_payment_count = 3 (클리핑 전)
        assert np.isfinite(result["late_payment_rate"].iloc[0])
        # credit_history_length=0이면 late_payment_count 그대로
        # 클리핑 후에도 finite여야 함
        assert result["late_payment_rate"].iloc[0] >= 0

    def test_credit_history_length_zero_no_late(self):
        """credit_history_length=0이고 연체 0인 경우"""
        df = _make_sample_df({"credit_history_length": 0, "late_payment_count": 0})
        result = preprocess(df, is_train=True)
        assert result["late_payment_rate"].iloc[0] == 0

    def test_no_nan_inf(self):
        """어떤 입력에도 NaN/Inf가 발생하지 않아야 한다"""
        df = _make_sample_df({"age": 18, "credit_history_length": 0})
        result = preprocess(df, is_train=True)
        assert not result.isnull().any().any(), "NaN 발견"
        assert not np.isinf(result.select_dtypes(include=[np.number]).values).any(), "Inf 발견"


class TestTrainInferenceConsistency:
    """학습/추론 모드 일관성 테스트"""

    def test_same_features_generated(self):
        """학습 모드와 추론 모드에서 동일한 파생 피처가 생성되어야 한다"""
        df_train = _make_sample_df(include_target=True)
        df_infer = _make_sample_df(include_target=False)

        result_train = preprocess(df_train, is_train=True)
        result_infer = preprocess(df_infer, is_train=False)

        train_derived = [c for c in result_train.columns if c not in
                         ["age", "income", "employment_years", "loan_amount",
                          "loan_term", "credit_history_length", "late_payment_count", "default"]]
        infer_derived = [c for c in result_infer.columns if c not in
                         ["age", "income", "employment_years", "loan_amount",
                          "loan_term", "credit_history_length", "late_payment_count"]]

        assert set(train_derived) == set(infer_derived)


class TestMissingValues:
    """결측치 처리 테스트"""

    def test_nan_filled(self):
        """결측치가 포함된 입력에도 결과에 NaN이 없어야 한다"""
        df = _make_sample_df()
        df.loc[0, "income"] = np.nan
        result = preprocess(df, is_train=True)
        assert not result.isnull().any().any()
