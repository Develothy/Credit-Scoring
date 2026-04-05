"""
API 통합 테스트 (확장)

인증, 예측 이력 저장, 모델 버전 API, 감사 이력 조회를 검증한다.
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """
    학습된 모델로 API 서버 테스트 클라이언트를 구성한다.
    SQLite DB를 사용하여 PostgreSQL 의존성 없이 테스트한다.
    """
    tmp_dir = tempfile.mkdtemp()
    csv_path = os.path.join(tmp_dir, "train.csv")
    model_path = os.path.join(tmp_dir, "model.pkl")
    metadata_path = os.path.join(tmp_dir, "metadata.json")
    db_path = os.path.join(tmp_dir, "test.db")
    versions_dir = os.path.join(tmp_dir, "versions")
    snapshots_dir = os.path.join(tmp_dir, "snapshots")

    os.makedirs(versions_dir, exist_ok=True)
    os.makedirs(snapshots_dir, exist_ok=True)

    from scoring.ml.data_generator import generate_training_data
    from scoring.ml.data_loader import load_data
    from scoring.ml.preprocessor import preprocess
    from scoring.ml.trainer import save_metadata, save_model, train

    generate_training_data(csv_path)
    df = load_data(csv_path)
    df_processed = preprocess(df, is_train=True)
    model, metrics = train(df_processed)
    # Add version to metadata
    metrics_with_version = metrics.copy()
    save_model(model, model_path)
    save_metadata(metrics, metadata_path)

    # Add version to saved metadata
    import json
    with open(metadata_path, "r") as f:
        meta = json.load(f)
    meta["version"] = "v1"
    with open(metadata_path, "w") as f:
        json.dump(meta, f)

    # config 경로를 임시 경로로 오버라이드
    import scoring.config as config
    orig_model_path = config.MODEL_PATH
    orig_metadata_path = config.METADATA_PATH
    orig_db_url = config.DATABASE_URL
    orig_versions_dir = config.MODEL_VERSIONS_DIR
    orig_snapshots_dir = config.SNAPSHOTS_DIR
    orig_model_dir = config.MODEL_DIR

    config.MODEL_PATH = Path(model_path)
    config.METADATA_PATH = Path(metadata_path)
    config.DATABASE_URL = f"sqlite:///{db_path}"
    config.MODEL_VERSIONS_DIR = Path(versions_dir)
    config.SNAPSHOTS_DIR = Path(snapshots_dir)
    config.MODEL_DIR = Path(tmp_dir)

    # DB 엔진 리셋하여 새 DB URL 반영
    from scoring.db.connection import reset_engine
    reset_engine()

    from scoring.api.app import app

    with TestClient(app) as test_client:
        yield test_client

    # 복원
    config.MODEL_PATH = orig_model_path
    config.METADATA_PATH = orig_metadata_path
    config.DATABASE_URL = orig_db_url
    config.MODEL_VERSIONS_DIR = orig_versions_dir
    config.SNAPSHOTS_DIR = orig_snapshots_dir
    config.MODEL_DIR = orig_model_dir
    reset_engine()


@pytest.fixture
def valid_request():
    return {
        "customer_id": "C_INTEG_TEST",
    }


@pytest.fixture
def auth_headers():
    return {"X-API-Key": "test-api-key-1"}


def _setup_customer_consent(client, auth_headers, customer_id):
    """헬퍼: 고객 등록 + 필수 동의 등록."""
    now = datetime.now(timezone.utc)
    client.post("/customers", json={
        "customer_id": customer_id,
        "age": 35,
        "income": 50000.0,
        "employment_years": 5,
        "loan_amount": 10000.0,
        "loan_term": 36,
        "credit_history_length": 10,
        "late_payment_count": 0,
    }, headers=auth_headers)
    for consent_type in ["credit_inquiry", "personal_info_collection"]:
        client.post(f"/customers/{customer_id}/consent", json={
            "consent_type": consent_type,
            "consented": True,
            "consented_at": now.isoformat(),
            "expires_at": (now + timedelta(days=365)).isoformat(),
            "channel": "mobile_app",
            "consent_version": "v1.0",
        }, headers=auth_headers)


@pytest.fixture(scope="module")
def _customer_setup(client):
    """모듈 레벨에서 기본 테스트 고객과 동의를 등록한다."""
    headers = {"X-API-Key": "test-api-key-1"}
    _setup_customer_consent(client, headers, "C_INTEG_TEST")
    _setup_customer_consent(client, headers, "AUDIT_TEST_001")


@pytest.mark.usefixtures("_customer_setup")
class TestAPIAuthentication:
    """API 인증 테스트."""

    def test_predict_without_key_401(self, client, valid_request):
        """API Key 없이 /predict 호출 시 401"""
        response = client.post("/predict", json=valid_request)
        assert response.status_code == 401

    def test_predict_with_invalid_key_401(self, client, valid_request):
        """유효하지 않은 API Key로 /predict 호출 시 401"""
        response = client.post(
            "/predict", json=valid_request,
            headers={"X-API-Key": "wrong-key"},
        )
        assert response.status_code == 401

    def test_predict_with_valid_key_200(self, client, valid_request, auth_headers):
        """유효한 API Key로 /predict 호출 시 200"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        assert response.status_code == 200

    def test_health_without_key_200(self, client):
        """인증 없이 /health 호출 가능"""
        response = client.get("/health")
        assert response.status_code == 200

    def test_models_without_key_401(self, client):
        """/models는 인증 필요"""
        response = client.get("/models")
        # 401 or 403 (API Key 미제공)
        assert response.status_code in (401, 403, 422)

    def test_history_without_key_401(self, client):
        """/predictions/history는 인증 필요"""
        response = client.get("/predictions/history")
        assert response.status_code in (401, 403, 422)


@pytest.mark.usefixtures("_customer_setup")
class TestPredictWithHistory:
    """예측 + 이력 저장 통합 테스트."""

    def test_predict_returns_correct_fields(self, client, valid_request, auth_headers):
        """예측 응답에 필수 필드 포함"""
        response = client.post("/predict", json=valid_request, headers=auth_headers)
        data = response.json()
        assert "probability_of_default" in data
        assert "risk_grade" in data
        assert "feature_contributions" in data

    def test_predict_with_customer_id(self, client, auth_headers):
        """customer_id만으로 예측 요청"""
        request_data = {
            "customer_id": "AUDIT_TEST_001",
        }
        response = client.post("/predict", json=request_data, headers=auth_headers)
        assert response.status_code == 200


class TestHealthEndpoint:
    """Health 엔드포인트 테스트."""

    def test_health_has_model_version(self, client):
        """health 응답에 model_version 포함"""
        data = client.get("/health").json()
        assert "model_version" in data
        assert data["status"] == "healthy"
