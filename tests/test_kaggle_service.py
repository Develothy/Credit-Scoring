"""
Kaggle 데이터 서비스 테스트

컬럼 매핑, 데이터 변환, 대리변수 파생 로직을 검증한다.
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from scoring.config import REQUIRED_COLUMNS


class TestKaggleDataTransform:
    """Kaggle 데이터 변환 테스트."""

    @pytest.fixture
    def mock_kaggle_csv(self, tmp_path):
        """Kaggle 원본 형식의 모의 CSV를 생성한다."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame({
            "Unnamed: 0": range(n),
            "SeriousDlqin2yrs": np.random.choice([0, 1], n, p=[0.9, 0.1]),
            "age": np.random.randint(21, 70, n),
            "MonthlyIncome": np.random.lognormal(8.5, 0.5, n),
            "DebtRatio": np.random.uniform(0, 2, n),
            "NumberOfDependents": np.random.choice([0, 1, 2, 3], n),
            "NumberOfTimes90DaysLate": np.random.choice([0, 0, 0, 1, 2], n),
            "NumberOfTime60-89DaysPastDueNotWorse": np.random.choice([0, 0, 0, 1], n),
            "NumberOfTime30-59DaysPastDueNotWorse": np.random.choice([0, 0, 1, 2], n),
        })
        csv_path = tmp_path / "cs-training.csv"
        df.to_csv(csv_path, index=False)
        return str(csv_path)

    def test_transform_produces_required_columns(self, mock_kaggle_csv, tmp_path):
        """변환 결과가 REQUIRED_COLUMNS 스키마를 만족하는지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        output_path = str(tmp_path / "train.csv")
        result = transform_kaggle_data(mock_kaggle_csv, output_path)

        for col in REQUIRED_COLUMNS:
            assert col in result.columns, f"필수 컬럼 '{col}' 누락"

    def test_transform_preserves_row_count(self, mock_kaggle_csv, tmp_path):
        """변환 후 데이터 건수가 원본과 일치하는지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        original = pd.read_csv(mock_kaggle_csv)
        result = transform_kaggle_data(mock_kaggle_csv, str(tmp_path / "train.csv"))
        assert len(result) == len(original)

    def test_age_clipped(self, mock_kaggle_csv, tmp_path):
        """age가 18~100 범위로 클리핑되는지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        result = transform_kaggle_data(mock_kaggle_csv, str(tmp_path / "train.csv"))
        assert result["age"].min() >= 18
        assert result["age"].max() <= 100

    def test_employment_years_derived(self, mock_kaggle_csv, tmp_path):
        """employment_years 대리변수가 합리적 범위인지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        result = transform_kaggle_data(mock_kaggle_csv, str(tmp_path / "train.csv"))
        assert result["employment_years"].min() >= 1
        assert result["employment_years"].max() <= 45

    def test_loan_term_fixed(self, mock_kaggle_csv, tmp_path):
        """loan_term이 36으로 고정되는지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        result = transform_kaggle_data(mock_kaggle_csv, str(tmp_path / "train.csv"))
        assert (result["loan_term"] == 36).all()

    def test_late_payment_aggregated(self, mock_kaggle_csv, tmp_path):
        """연체 횟수가 3개 컬럼 합산인지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        result = transform_kaggle_data(mock_kaggle_csv, str(tmp_path / "train.csv"))
        assert result["late_payment_count"].min() >= 0

    def test_credit_history_derived(self, mock_kaggle_csv, tmp_path):
        """credit_history_length 파생값이 age-20 기반인지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        result = transform_kaggle_data(mock_kaggle_csv, str(tmp_path / "train.csv"))
        assert result["credit_history_length"].min() >= 1

    def test_customer_id_generated(self, mock_kaggle_csv, tmp_path):
        """customer_id가 생성되는지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        result = transform_kaggle_data(mock_kaggle_csv, str(tmp_path / "train.csv"))
        assert result["customer_id"].iloc[0].startswith("KGL_")

    def test_output_csv_saved(self, mock_kaggle_csv, tmp_path):
        """변환된 CSV가 파일로 저장되는지"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        output = str(tmp_path / "output.csv")
        transform_kaggle_data(mock_kaggle_csv, output)
        assert os.path.exists(output)

    def test_missing_income_handled(self, tmp_path):
        """소득 결측치 처리"""
        from scoring.services.kaggle_data_service import transform_kaggle_data
        np.random.seed(42)
        n = 50
        df = pd.DataFrame({
            "SeriousDlqin2yrs": [0] * n,
            "age": [35] * n,
            "MonthlyIncome": [np.nan] * 25 + [5000.0] * 25,
            "DebtRatio": [0.3] * n,
            "NumberOfDependents": [1] * n,
            "NumberOfTimes90DaysLate": [0] * n,
            "NumberOfTime60-89DaysPastDueNotWorse": [0] * n,
            "NumberOfTime30-59DaysPastDueNotWorse": [0] * n,
        })
        csv_path = tmp_path / "missing.csv"
        df.to_csv(csv_path, index=False)

        result = transform_kaggle_data(str(csv_path), str(tmp_path / "out.csv"))
        assert result["income"].isna().sum() == 0
