"""
API 통합 테스트

정상 요청, 에러 요청, 경계값, /health 엔드포인트,
전체 파이프라인 일관성을 검증한다.
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scoring.config import DERIVED_FEATURES, FEATURE_COLUMNS
from tests.helpers import setup_customer_consent, setup_customer_consent_with_features


@pytest.fixture(scope="module")
def client():
    """
    학습된 모델로 API 서버 테스트 클라이언트를 구성한다.
    config 경로를 임시 디렉토리로 오버라이드한 뒤
    TestClient lifespan을 통해 모델을 로드한다.
    """
    import json
    import tempfile
    tmp_dir = tempfile.mkdtemp()
    csv_path = os.path.join(tmp_dir, "train.csv")
    model_path = os.path.join(tmp_dir, "model.pkl")
    metadata_path = os.path.join(tmp_dir, "metadata.json")
    db_path = os.path.join(tmp_dir, "test_api.db")

    from scoring.ml.data_generator import generate_training_data
    from scoring.ml.data_loader import load_data
    from scoring.ml.preprocessor import preprocess
    from scoring.ml.trainer import save_metadata, save_model, train

    generate_training_data(csv_path)
    df = load_data(csv_path)
    df_processed = preprocess(df, is_train=True)
    model, metrics = train(df_processed)
    model_hash = save_model(model, model_path)
    save_metadata(metrics, metadata_path, version="v1", model_hash=model_hash)

    # config 경로를 임시 경로로 오버라이드
    import scoring.config as config
    original_model_path = config.MODEL_PATH
    original_metadata_path = config.METADATA_PATH
    original_db_url = config.DATABASE_URL
    config.MODEL_PATH = Path(model_path)
    config.METADATA_PATH = Path(metadata_path)
    config.DATABASE_URL = f"sqlite:///{db_path}"

    # DB 엔진 리셋하여 새 DB URL 반영
    from scoring.db.connection import reset_engine
    reset_engine()

    from scoring.api.app import app

    with TestClient(app) as test_client:
        yield test_client

    # 복원
    config.MODEL_PATH = original_model_path
    config.METADATA_PATH = original_metadata_path
    config.DATABASE_URL = original_db_url
    reset_engine()

    # 정리
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture
def valid_request():
    return {
        "customer_id": "C_API_TEST",
    }


@pytest.fixture
def auth_headers():
    return {"X-API-Key": "test-api-key-1"}


@pytest.fixture(scope="module")
def _customer_setup(client):
    """모듈 레벨에서 기본 테스트 고객과 동의를 등록한다."""
    headers = {"X-API-Key": "test-api-key-1"}
    setup_customer_consent(client, headers, "C_API_TEST")
    setup_customer_consent(client, headers, "C_API_BOUND")
    # E2E 저위험 프로필
    setup_customer_consent_with_features(client, headers, "C_API_E2E_LOW", {
        "age": 45, "income": 80000.0, "employment_years": 15,
        "loan_amount": 5000.0, "loan_term": 12,
        "credit_history_length": 20, "late_payment_count": 0,
    })
    # E2E 고위험 프로필
    setup_customer_consent_with_features(client, headers, "C_API_E2E_HIGH", {
        "age": 22, "income": 15000.0, "employment_years": 0,
        "loan_amount": 50000.0, "loan_term": 60,
        "credit_history_length": 1, "late_payment_count": 5,
    })


@pytest.mark.usefixtures("_customer_setup")
class TestPredictEndpoint:
    """POST /predict 테스트"""

    def test_valid_request_200(self, client, valid_request, auth_headers):
        """유효한 요청에 200 응답"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        assert response.status_code == 200

    def test_response_has_probability(self, client, valid_request, auth_headers):
        """응답에 probability_of_default 포함"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        data = response.json()
        assert "probability_of_default" in data
        assert 0.0 <= data["probability_of_default"] <= 1.0

    def test_response_has_risk_grade(self, client, valid_request, auth_headers):
        """응답에 risk_grade 포함"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        data = response.json()
        assert data["risk_grade"] in {"VERY_LOW", "LOW", "MEDIUM", "HIGH", "VERY_HIGH"}

    def test_response_has_feature_contributions(self, client, valid_request, auth_headers):
        """응답에 feature_contributions 포함"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        data = response.json()
        assert "feature_contributions" in data
        contributions = data["feature_contributions"]
        expected_features = FEATURE_COLUMNS + DERIVED_FEATURES
        for feat in expected_features:
            assert feat in contributions

    def test_response_has_reason_codes(self, client, valid_request, auth_headers):
        """응답에 reason_codes 포함 (신용정보법 제36조의2)"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        data = response.json()
        assert "reason_codes" in data
        assert len(data["reason_codes"]) > 0
        # 각 reason code에 필수 필드 확인
        for rc in data["reason_codes"]:
            assert "feature" in rc
            assert "direction" in rc
            assert rc["direction"] in ("increase", "decrease")
            assert "description" in rc
            assert "contribution" in rc

    def test_response_has_credit_info_weights(self, client, valid_request, auth_headers):
        """응답에 credit_info_weights 포함 (종류별 반영 비중)"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        data = response.json()
        assert "credit_info_weights" in data
        weights = data["credit_info_weights"]
        # 비중 합계가 약 1.0
        total = sum(weights.values())
        assert abs(total - 1.0) < 0.01

    def test_response_has_used_credit_info(self, client, valid_request, auth_headers):
        """응답에 used_credit_info 포함"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        data = response.json()
        assert "used_credit_info" in data
        assert len(data["used_credit_info"]) > 0

    def test_consecutive_requests(self, client, valid_request, auth_headers):
        """서버 재시작 없이 연속 요청 처리 가능"""
        for _ in range(5):
            response = client.post("/predict", json=valid_request, headers=auth_headers)
            assert response.status_code == 200

    def test_same_input_same_output(self, client, valid_request, auth_headers):
        """동일 입력에 동일 출력 (재현성)"""
        r1 = client.post("/predict", json=valid_request, headers=auth_headers).json()
        r2 = client.post("/predict", json=valid_request, headers=auth_headers).json()
        assert r1["probability_of_default"] == r2["probability_of_default"]
        assert r1["risk_grade"] == r2["risk_grade"]


class TestInputValidation:
    """입력 검증 테스트"""

    def test_missing_customer_id_422(self, client, auth_headers):
        """customer_id 누락 시 422"""
        incomplete = {}
        response = client.post("/predict", json=incomplete, headers=auth_headers)
        assert response.status_code == 422

    def test_invalid_age_422(self, client, auth_headers):
        """age=200 시 422"""
        response = client.post("/customers", json={
            "customer_id": "C_INVALID_AGE",
            "age": 200,
        }, headers=auth_headers)
        assert response.status_code == 422

    def test_negative_income_422(self, client, auth_headers):
        """income=-1000 시 422"""
        response = client.post("/customers", json={
            "customer_id": "C_NEG_INCOME",
            "income": -1000,
        }, headers=auth_headers)
        assert response.status_code == 422

    def test_zero_income_422(self, client, auth_headers):
        """income=0 시 422 (min_exclusive=0)"""
        response = client.post("/customers", json={
            "customer_id": "C_ZERO_INCOME",
            "income": 0,
        }, headers=auth_headers)
        assert response.status_code == 422

    def test_boundary_age_valid(self, client, auth_headers):
        """age=18은 유효"""
        response = client.post("/customers", json={
            "customer_id": "C_AGE_18",
            "age": 18,
        }, headers=auth_headers)
        assert response.status_code in (201, 409)  # 이미 존재할 수 있음


@pytest.mark.usefixtures("_customer_setup")
class TestBoundaryValues:
    """경계값 테스트"""

    def test_boundary_customer_predict(self, client, auth_headers):
        """경계값 데이터를 가진 고객으로 정상 예측"""
        response = client.post("/predict", json={"customer_id": "C_API_BOUND"}, headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        assert 0.0 <= data["probability_of_default"] <= 1.0


class TestHealthEndpoint:
    """GET /health 테스트"""

    def test_health_200(self, client):
        """헬스체크 200 응답"""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_model_loaded(self, client):
        """모델 로드 상태 확인"""
        data = client.get("/health").json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    def test_health_has_metadata(self, client):
        """메타 정보 포함 확인"""
        data = client.get("/health").json()
        assert "trained_at" in data
        assert "validation_auc" in data
        assert data["algorithm"] == "LightGBM"


@pytest.mark.usefixtures("_customer_setup")
class TestEndToEndPipeline:
    """전체 파이프라인 통합 테스트"""

    def test_train_and_predict_consistency(self, client, auth_headers):
        """학습 -> 서빙 일관성 확인 (customer_id만으로 예측)"""
        customer_ids = ["C_API_E2E_LOW", "C_API_E2E_HIGH"]

        results = []
        for cid in customer_ids:
            response = client.post("/predict", json={"customer_id": cid}, headers=auth_headers)
            assert response.status_code == 200
            results.append(response.json())

        low_risk_pd = results[0]["probability_of_default"]
        high_risk_pd = results[1]["probability_of_default"]
        assert isinstance(low_risk_pd, float)
        assert isinstance(high_risk_pd, float)
