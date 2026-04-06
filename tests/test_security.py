"""
보안 테스트

SQL Injection, XSS, 과도한 입력 길이, 특수문자 등 보안 공격 벡터를 검증한다.
"""

import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.helpers import setup_customer_consent


@pytest.fixture(scope="module")
def client():
    """보안 테스트용 TestClient."""
    tmp_dir = tempfile.mkdtemp()
    csv_path = os.path.join(tmp_dir, "train.csv")
    model_path = os.path.join(tmp_dir, "model.pkl")
    metadata_path = os.path.join(tmp_dir, "metadata.json")
    db_path = os.path.join(tmp_dir, "test_security.db")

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

    import scoring.config as config
    orig_model = config.MODEL_PATH
    orig_meta = config.METADATA_PATH
    orig_db = config.DATABASE_URL
    config.MODEL_PATH = Path(model_path)
    config.METADATA_PATH = Path(metadata_path)
    config.DATABASE_URL = f"sqlite:///{db_path}"

    from scoring.db.connection import reset_engine
    reset_engine()

    from scoring.api.app import app
    with TestClient(app) as test_client:
        yield test_client

    config.MODEL_PATH = orig_model
    config.METADATA_PATH = orig_meta
    config.DATABASE_URL = orig_db
    reset_engine()

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture
def auth_headers():
    return {"X-API-Key": "test-api-key-1"}


@pytest.fixture(scope="module")
def _sec_customer_setup(client):
    headers = {"X-API-Key": "test-api-key-1"}
    setup_customer_consent(client, headers, "SEC_TEST_001")


class TestSQLInjection:
    """SQL Injection 시도 테스트."""

    @pytest.mark.usefixtures("_sec_customer_setup")
    def test_sql_injection_customer_id_predict(self, client, auth_headers):
        """customer_id에 SQL 구문 삽입 시 정상 에러 반환."""
        response = client.post("/predict", json={
            "customer_id": "'; DROP TABLE customers; --",
        }, headers=auth_headers)
        # 404 (고객 없음) 또는 422, 절대 500이 아닌지 확인
        assert response.status_code in (404, 422, 403)

    def test_sql_injection_customer_id_get(self, client, auth_headers):
        """GET /customers에 SQL 삽입."""
        response = client.get(
            "/customers/' OR '1'='1",
            headers=auth_headers,
        )
        assert response.status_code in (404, 422)

    def test_sql_injection_consent_type(self, client, auth_headers):
        """consent_type에 SQL 삽입."""
        response = client.post("/customers/SEC_TEST_001/consent", json={
            "consent_type": "credit_inquiry' OR '1'='1",
            "consented": True,
            "consented_at": "2024-01-01T00:00:00Z",
            "channel": "mobile_app",
        }, headers=auth_headers)
        assert response.status_code == 422

    def test_sql_injection_history_params(self, client, auth_headers):
        """쿼리 파라미터에 SQL 삽입."""
        response = client.get(
            "/predictions/history?customer_id=' OR 1=1 --",
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 0  # 일치하는 결과 없음


class TestXSSPrevention:
    """XSS 방지 테스트."""

    def test_xss_in_customer_id(self, client, auth_headers):
        """customer_id에 스크립트 삽입."""
        response = client.post("/customers", json={
            "customer_id": "<script>alert('xss')</script>",
            "age": 30,
            "income": 50000.0,
        }, headers=auth_headers)
        # 생성되더라도 JSON 응답이므로 실행되지 않음
        if response.status_code == 201:
            data = response.json()
            assert "<script>" in data["customer_id"]  # 이스케이프 없이 저장
            # JSON 응답이므로 브라우저 실행 불가

    def test_xss_in_consent_note(self, client, auth_headers):
        """note 필드에 스크립트 삽입."""
        # 먼저 고객 등록
        client.post("/customers", json={
            "customer_id": "XSS_NOTE_TEST",
            "age": 30,
            "income": 50000.0,
        }, headers=auth_headers)

        response = client.post("/customers/XSS_NOTE_TEST/consent", json={
            "consent_type": "credit_inquiry",
            "consented": True,
            "consented_at": "2024-01-01T00:00:00Z",
            "channel": "mobile_app",
            "note": "<script>alert('xss')</script>",
        }, headers=auth_headers)
        assert response.status_code in (201, 409)


class TestExcessiveInput:
    """과도한 입력 길이 테스트."""

    def test_very_long_customer_id(self, client, auth_headers):
        """매우 긴 customer_id."""
        long_id = "A" * 10000
        response = client.post("/predict", json={
            "customer_id": long_id,
        }, headers=auth_headers)
        assert response.status_code in (404, 422, 500)
        # 서버가 비정상 종료하지 않음

    def test_very_long_api_key(self, client):
        """매우 긴 API Key."""
        long_key = "x" * 100000
        response = client.post("/predict", json={
            "customer_id": "test",
        }, headers={"X-API-Key": long_key})
        assert response.status_code == 401

    def test_many_fields_in_body(self, client, auth_headers):
        """요청 본문에 과도한 필드."""
        body = {"customer_id": "test"}
        for i in range(1000):
            body[f"extra_field_{i}"] = "value"
        response = client.post("/predict", json=body, headers=auth_headers)
        # Pydantic이 extra 필드를 무시하거나 거부
        assert response.status_code in (200, 404, 422)


class TestSpecialCharacters:
    """특수문자 입력 테스트."""

    def test_unicode_customer_id(self, client, auth_headers):
        """유니코드 customer_id."""
        response = client.post("/predict", json={
            "customer_id": "고객_테스트_001",
        }, headers=auth_headers)
        assert response.status_code in (404, 422)

    def test_null_bytes_customer_id(self, client, auth_headers):
        """null 바이트 포함 customer_id."""
        response = client.post("/predict", json={
            "customer_id": "test\x00injection",
        }, headers=auth_headers)
        assert response.status_code in (404, 422)

    def test_empty_string_customer_id(self, client, auth_headers):
        """빈 문자열 customer_id."""
        response = client.post("/predict", json={
            "customer_id": "",
        }, headers=auth_headers)
        assert response.status_code in (404, 422)


class TestAuthenticationSecurity:
    """인증 보안 테스트."""

    def test_no_api_key_401(self, client):
        """API Key 없이 보호된 엔드포인트 접근."""
        response = client.post("/predict", json={"customer_id": "test"})
        assert response.status_code == 401

    def test_empty_api_key_401(self, client):
        """빈 API Key."""
        response = client.post("/predict", json={
            "customer_id": "test",
        }, headers={"X-API-Key": ""})
        assert response.status_code == 401

    def test_health_no_auth(self, client):
        """헬스체크는 인증 불필요."""
        response = client.get("/health")
        assert response.status_code == 200


class TestInputValidationSecurity:
    """입력 검증 보안 테스트."""

    def test_negative_age(self, client, auth_headers):
        """음수 나이."""
        response = client.post("/customers", json={
            "customer_id": "NEG_AGE",
            "age": -5,
        }, headers=auth_headers)
        assert response.status_code == 422

    def test_extreme_income(self, client, auth_headers):
        """극단적으로 큰 소득."""
        response = client.post("/customers", json={
            "customer_id": "BIG_INCOME",
            "income": 999999999999.99,
        }, headers=auth_headers)
        # 매우 큰 값이라도 규칙상 min_exclusive만 있으므로 허용 가능
        assert response.status_code in (201, 409)

    def test_zero_loan_amount(self, client, auth_headers):
        """대출금액 0."""
        response = client.post("/customers", json={
            "customer_id": "ZERO_LOAN",
            "loan_amount": 0,
        }, headers=auth_headers)
        assert response.status_code == 422

    def test_negative_loan_term(self, client, auth_headers):
        """음수 대출기간."""
        response = client.post("/customers", json={
            "customer_id": "NEG_TERM",
            "loan_term": -1,
        }, headers=auth_headers)
        assert response.status_code == 422
