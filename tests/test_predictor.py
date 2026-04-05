"""
예측 모듈 단위 테스트

모델 로드, 단건 예측, 확률값 범위, risk_grade 매핑, SHAP 기여도 반환을 검증한다.
"""

import os
import tempfile

import numpy as np
import pytest

from scoring.config import DERIVED_FEATURES, FEATURE_COLUMNS, RISK_GRADE_THRESHOLDS
from scoring.ml.data_generator import generate_training_data
from scoring.ml.data_loader import load_data
from scoring.ml.predictor import _get_risk_grade, load_model, predict
from scoring.ml.preprocessor import preprocess
from scoring.ml.trainer import save_model, train


@pytest.fixture(scope="module")
def model_and_path():
    """학습된 모델과 저장 경로를 제공한다."""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        csv_path = f.name
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        model_path = f.name

    try:
        generate_training_data(csv_path)
        df = load_data(csv_path)
        df_processed = preprocess(df, is_train=True)
        model, _ = train(df_processed)
        save_model(model, model_path)
        # load_model을 통해 파이프라인(클리핑 범위)을 복원하고 SHAP Explainer를 초기화
        loaded_model = load_model(model_path)
        yield loaded_model, model_path
    finally:
        os.unlink(csv_path)
        os.unlink(model_path)


@pytest.fixture
def sample_input():
    """표준 테스트 입력"""
    return {
        "age": 35,
        "income": 50000.0,
        "employment_years": 5,
        "loan_amount": 10000.0,
        "loan_term": 36,
        "credit_history_length": 10,
        "late_payment_count": 0,
    }


class TestModelLoad:
    """모델 로드 테스트"""

    def test_load_existing_model(self, model_and_path):
        """존재하는 모델 파일 로드 성공"""
        _, model_path = model_and_path
        model = load_model(model_path)
        assert model is not None
        assert hasattr(model, "predict_proba")

    def test_load_nonexistent_model(self):
        """존재하지 않는 모델 파일 로드 시 FileNotFoundError"""
        with pytest.raises(FileNotFoundError):
            load_model("/nonexistent/path/model.pkl")


class TestPrediction:
    """예측 테스트"""

    def test_probability_range(self, model_and_path, sample_input):
        """확률값이 0~1 사이여야 한다"""
        model, _ = model_and_path
        result = predict(model, sample_input)
        pd_val = result["probability_of_default"]
        assert 0.0 <= pd_val <= 1.0, f"확률값 범위 초과: {pd_val}"

    def test_risk_grade_valid(self, model_and_path, sample_input):
        """risk_grade가 5등급 중 하나여야 한다"""
        model, _ = model_and_path
        result = predict(model, sample_input)
        valid_grades = {"VERY_LOW", "LOW", "MEDIUM", "HIGH", "VERY_HIGH"}
        assert result["risk_grade"] in valid_grades

    def test_feature_contributions_present(self, model_and_path, sample_input):
        """feature_contributions가 모든 피처에 대해 반환되어야 한다"""
        model, _ = model_and_path
        result = predict(model, sample_input)
        contributions = result["feature_contributions"]

        expected_features = FEATURE_COLUMNS + DERIVED_FEATURES
        for feat in expected_features:
            assert feat in contributions, f"피처 기여도에 '{feat}' 누락"
            assert isinstance(contributions[feat], float)

    def test_response_structure(self, model_and_path, sample_input):
        """응답 구조가 올바라야 한다"""
        model, _ = model_and_path
        result = predict(model, sample_input)
        assert "probability_of_default" in result
        assert "risk_grade" in result
        assert "feature_contributions" in result

    def test_boundary_age_18(self, model_and_path):
        """age=18 경계값에서 정상 동작"""
        model, _ = model_and_path
        input_data = {
            "age": 18,
            "income": 20000.0,
            "employment_years": 0,
            "loan_amount": 5000.0,
            "loan_term": 12,
            "credit_history_length": 0,
            "late_payment_count": 0,
        }
        result = predict(model, input_data)
        assert 0.0 <= result["probability_of_default"] <= 1.0

    def test_boundary_credit_history_zero(self, model_and_path):
        """credit_history_length=0 경계값에서 정상 동작"""
        model, _ = model_and_path
        input_data = {
            "age": 25,
            "income": 30000.0,
            "employment_years": 2,
            "loan_amount": 8000.0,
            "loan_term": 24,
            "credit_history_length": 0,
            "late_payment_count": 2,
        }
        result = predict(model, input_data)
        assert 0.0 <= result["probability_of_default"] <= 1.0
        assert np.isfinite(result["probability_of_default"])


class TestRiskGrade:
    """risk_grade 등급 매핑 테스트"""

    def test_very_low(self):
        assert _get_risk_grade(0.05) == "VERY_LOW"

    def test_low(self):
        assert _get_risk_grade(0.15) == "LOW"

    def test_medium(self):
        assert _get_risk_grade(0.35) == "MEDIUM"

    def test_high(self):
        assert _get_risk_grade(0.60) == "HIGH"

    def test_very_high(self):
        assert _get_risk_grade(0.80) == "VERY_HIGH"

    def test_boundary_0_1(self):
        assert _get_risk_grade(0.1) == "LOW"

    def test_boundary_0_25(self):
        assert _get_risk_grade(0.25) == "MEDIUM"

    def test_boundary_0_5(self):
        assert _get_risk_grade(0.5) == "HIGH"

    def test_boundary_0_75(self):
        assert _get_risk_grade(0.75) == "VERY_HIGH"

    def test_boundary_zero(self):
        assert _get_risk_grade(0.0) == "VERY_LOW"

    def test_boundary_one(self):
        assert _get_risk_grade(1.0) == "VERY_HIGH"
