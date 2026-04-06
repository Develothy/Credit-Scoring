"""
동의 검증 흐름 통합 테스트

고객 등록 -> 동의 등록 -> 예측의 전체 흐름과
동의 없음/만료/철회/비활성 고객/DB 미연결 등 다양한 시나리오를 검증한다.
"""

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """
    학습된 모델 + SQLite DB로 API 테스트 클라이언트를 구성한다.
    """
    tmp_dir = tempfile.mkdtemp()
    csv_path = os.path.join(tmp_dir, "train.csv")
    model_path = os.path.join(tmp_dir, "model.pkl")
    metadata_path = os.path.join(tmp_dir, "metadata.json")
    db_path = os.path.join(tmp_dir, "test_consent.db")

    from scoring.ml.data_generator import generate_training_data
    from scoring.ml.data_loader import load_data
    from scoring.ml.preprocessor import preprocess
    from scoring.ml.trainer import save_metadata, save_model, train

    generate_training_data(csv_path)
    df = load_data(csv_path)
    df_processed = preprocess(df, is_train=True)
    model, metrics = train(df_processed)
    save_model(model, model_path)
    save_metadata(metrics, metadata_path)

    with open(metadata_path, "r") as f:
        meta = json.load(f)
    meta["version"] = "v1"
    with open(metadata_path, "w") as f:
        json.dump(meta, f)

    import scoring.config as config
    orig_model_path = config.MODEL_PATH
    orig_metadata_path = config.METADATA_PATH
    orig_db_url = config.DATABASE_URL

    config.MODEL_PATH = Path(model_path)
    config.METADATA_PATH = Path(metadata_path)
    config.DATABASE_URL = f"sqlite:///{db_path}"

    from scoring.db.connection import reset_engine
    reset_engine()

    from scoring.api.app import app

    with TestClient(app) as test_client:
        yield test_client

    config.MODEL_PATH = orig_model_path
    config.METADATA_PATH = orig_metadata_path
    config.DATABASE_URL = orig_db_url
    reset_engine()


@pytest.fixture
def auth_headers():
    return {"X-API-Key": "test-api-key-1"}


@pytest.fixture
def valid_predict_request():
    return {
        "customer_id": "C1001",
    }


def _register_customer(client, auth_headers, customer_id="C1001"):
    """헬퍼: 고객을 등록한다."""
    return client.post("/customers", json={
        "customer_id": customer_id,
        "age": 35,
        "income": 50000.0,
        "employment_years": 5,
        "loan_amount": 10000.0,
        "loan_term": 36,
        "credit_history_length": 10,
        "late_payment_count": 0,
    }, headers=auth_headers)


def _register_consent(client, auth_headers, customer_id="C1001",
                       consent_type="credit_inquiry", consented=True,
                       expires_at=None):
    """헬퍼: 동의를 등록한다."""
    now = datetime.now(timezone.utc)
    body = {
        "consent_type": consent_type,
        "consented": consented,
        "consented_at": now.isoformat(),
        "channel": "mobile_app",
        "consent_version": "v1.0",
        "registered_by": "api_key:admin_01",
        "evidence_ref": f"dms://consent/{customer_id}_{consent_type}.pdf",
    }
    if expires_at is not None:
        body["expires_at"] = expires_at.isoformat()
    else:
        body["expires_at"] = (now + timedelta(days=365)).isoformat()
    return client.post(
        f"/customers/{customer_id}/consent",
        json=body,
        headers=auth_headers,
    )


class TestCustomerEndpoints:
    """고객 CRUD 엔드포인트 테스트."""

    def test_create_customer_201(self, client, auth_headers):
        """고객 등록이 201을 반환한다."""
        # 고유한 customer_id 사용
        resp = _register_customer(client, auth_headers, "C_CREATE_1")
        assert resp.status_code == 201
        data = resp.json()
        assert data["customer_id"] == "C_CREATE_1"
        assert data["is_active"] is True

    def test_create_duplicate_customer_409(self, client, auth_headers):
        """중복 customer_id 시 409를 반환한다."""
        _register_customer(client, auth_headers, "C_DUP_1")
        resp = _register_customer(client, auth_headers, "C_DUP_1")
        assert resp.status_code == 409

    def test_get_customer_200(self, client, auth_headers):
        """고객 조회가 200을 반환한다."""
        _register_customer(client, auth_headers, "C_GET_1")
        resp = client.get("/customers/C_GET_1", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["customer_id"] == "C_GET_1"

    def test_get_nonexistent_customer_404(self, client, auth_headers):
        """존재하지 않는 고객 조회 시 404를 반환한다."""
        resp = client.get("/customers/C9999", headers=auth_headers)
        assert resp.status_code == 404
        assert resp.json()["error"] == "customer_not_found"

    def test_update_customer_200(self, client, auth_headers):
        """고객 수정이 200을 반환한다."""
        _register_customer(client, auth_headers, "C_UPD_1")
        resp = client.put("/customers/C_UPD_1", json={"income": 60000.0}, headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["income"] == 60000.0

    def test_update_nonexistent_customer_404(self, client, auth_headers):
        """존재하지 않는 고객 수정 시 404를 반환한다."""
        resp = client.put("/customers/C9999", json={"income": 60000.0}, headers=auth_headers)
        assert resp.status_code == 404

    def test_customer_requires_auth(self, client):
        """인증 없이 고객 API 호출 시 401을 반환한다."""
        resp = client.post("/customers", json={"customer_id": "CNOAUTH"})
        assert resp.status_code == 401


class TestConsentEndpoints:
    """동의 관리 엔드포인트 테스트."""

    def test_create_consent_201(self, client, auth_headers):
        """동의 등록이 201을 반환한다."""
        _register_customer(client, auth_headers, "C_CON_1")
        resp = _register_consent(client, auth_headers, "C_CON_1")
        assert resp.status_code == 201
        data = resp.json()
        assert data["customer_id"] == "C_CON_1"
        assert data["consent_type"] == "credit_inquiry"
        assert data["consented"] is True
        assert data["registered_by"] == "api_key:admin_01"

    def test_consent_without_customer_404(self, client, auth_headers):
        """고객 미등록 상태에서 동의 등록 시 404를 반환한다."""
        resp = _register_consent(client, auth_headers, "C_NOTEXIST")
        assert resp.status_code == 404
        assert resp.json()["error"] == "customer_not_found"

    def test_invalid_consent_type_422(self, client, auth_headers):
        """유효하지 않은 consent_type 시 422를 반환한다."""
        _register_customer(client, auth_headers, "C_CON_INV")
        resp = client.post("/customers/C_CON_INV/consent", json={
            "consent_type": "invalid_type",
            "consented": True,
            "consented_at": datetime.now(timezone.utc).isoformat(),
            "channel": "mobile_app",
        }, headers=auth_headers)
        assert resp.status_code == 422

    def test_invalid_channel_422(self, client, auth_headers):
        """유효하지 않은 channel 시 422를 반환한다."""
        _register_customer(client, auth_headers, "C_CON_CH")
        resp = client.post("/customers/C_CON_CH/consent", json={
            "consent_type": "credit_inquiry",
            "consented": True,
            "consented_at": datetime.now(timezone.utc).isoformat(),
            "channel": "invalid_channel",
        }, headers=auth_headers)
        assert resp.status_code == 422

    def test_get_consent_history(self, client, auth_headers):
        """동의 이력 조회가 정상 동작한다."""
        _register_customer(client, auth_headers, "C_HIST_1")
        _register_consent(client, auth_headers, "C_HIST_1", "credit_inquiry")
        _register_consent(client, auth_headers, "C_HIST_1", "personal_info_collection")

        resp = client.get("/customers/C_HIST_1/consent", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["customer_id"] == "C_HIST_1"
        assert data["total"] == 2
        assert len(data["consents"]) == 2

    def test_consent_requires_auth(self, client):
        """인증 없이 동의 API 호출 시 401을 반환한다."""
        resp = client.get("/customers/C1001/consent")
        assert resp.status_code == 401


class TestAuditConsentEndpoint:
    """감사용 동의 이력 추출 테스트."""

    def test_audit_consents_200(self, client, auth_headers):
        """감사용 동의 이력 추출이 200을 반환한다."""
        _register_customer(client, auth_headers, "C_AUDIT_1")
        _register_consent(client, auth_headers, "C_AUDIT_1", "credit_inquiry")

        resp = client.get("/audit/consents", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "items" in data
        assert "total" in data
        assert "limit" in data
        assert "offset" in data

    def test_audit_consents_filter_by_customer(self, client, auth_headers):
        """고객별 감사 이력 필터링이 동작한다."""
        resp = client.get(
            "/audit/consents", params={"customer_id": "C_AUDIT_1"},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        for item in data["items"]:
            assert item["customer_id"] == "C_AUDIT_1"


class TestPredictConsentVerification:
    """POST /predict 동의 검증 테스트."""

    def test_predict_with_valid_consent_200(self, client, auth_headers, valid_predict_request):
        """유효한 동의가 있는 고객의 예측이 200을 반환한다."""
        cid = "C_PRED_OK"
        _register_customer(client, auth_headers, cid)
        from scoring.config import REQUIRED_CONSENT_TYPES_FOR_PREDICT
        for ct in REQUIRED_CONSENT_TYPES_FOR_PREDICT:
            _register_consent(client, auth_headers, cid, ct)

        req = {"customer_id": cid}
        resp = client.post("/predict", json=req, headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "probability_of_default" in data
        assert "risk_grade" in data

    def test_predict_without_customer_404(self, client, auth_headers, valid_predict_request):
        """미등록 고객으로 예측 시 404를 반환한다."""
        req = valid_predict_request.copy()
        req["customer_id"] = "C_NOT_REG"
        resp = client.post("/predict", json=req, headers=auth_headers)
        assert resp.status_code == 404
        assert resp.json()["error"] == "customer_not_found"

    def test_predict_without_consent_403(self, client, auth_headers, valid_predict_request):
        """동의 없는 고객으로 예측 시 403을 반환한다."""
        cid = "C_NO_CON"
        _register_customer(client, auth_headers, cid)

        req = {"customer_id": cid}
        resp = client.post("/predict", json=req, headers=auth_headers)
        assert resp.status_code == 403
        assert resp.json()["error"] == "consent_required"

    def test_predict_with_only_credit_inquiry_403(self, client, auth_headers, valid_predict_request):
        """credit_inquiry만 있고 personal_info_collection 없이 예측 시 403을 반환한다."""
        cid = "C_ONLY_CI"
        _register_customer(client, auth_headers, cid)
        _register_consent(client, auth_headers, cid, "credit_inquiry")

        req = {"customer_id": cid}
        resp = client.post("/predict", json=req, headers=auth_headers)
        assert resp.status_code == 403
        assert resp.json()["error"] == "consent_required"
        assert "personal_info_collection" in resp.json()["detail"]

    def test_predict_with_expired_consent_403(self, client, auth_headers, valid_predict_request):
        """만료된 동의로 예측 시 403을 반환한다."""
        cid = "C_EXP_CON"
        _register_customer(client, auth_headers, cid)

        expired = datetime.now(timezone.utc) - timedelta(days=1)
        _register_consent(client, auth_headers, cid, "credit_inquiry", expires_at=expired)
        _register_consent(client, auth_headers, cid, "personal_info_collection", expires_at=expired)

        req = {"customer_id": cid}
        resp = client.post("/predict", json=req, headers=auth_headers)
        assert resp.status_code == 403
        assert resp.json()["error"] == "consent_required"

    def test_predict_with_withdrawn_consent_403(self, client, auth_headers, valid_predict_request):
        """철회된 동의로 예측 시 403을 반환한다."""
        cid = "C_WDRAW"
        _register_customer(client, auth_headers, cid)
        _register_consent(client, auth_headers, cid, "credit_inquiry")
        _register_consent(client, auth_headers, cid, "personal_info_collection")

        # 철회
        _register_consent(client, auth_headers, cid, "credit_inquiry", consented=False)

        req = {"customer_id": cid}
        resp = client.post("/predict", json=req, headers=auth_headers)
        assert resp.status_code == 403
        assert resp.json()["error"] == "consent_required"

    def test_predict_with_re_consent_after_withdrawal_200(self, client, auth_headers, valid_predict_request):
        """철회 후 재동의 시 예측이 200을 반환한다."""
        cid = "C_RECON"
        _register_customer(client, auth_headers, cid)
        from scoring.config import REQUIRED_CONSENT_TYPES_FOR_PREDICT
        for ct in REQUIRED_CONSENT_TYPES_FOR_PREDICT:
            _register_consent(client, auth_headers, cid, ct)

        # 철회
        _register_consent(client, auth_headers, cid, "credit_inquiry", consented=False)

        # 재동의
        _register_consent(client, auth_headers, cid, "credit_inquiry")

        req = {"customer_id": cid}
        resp = client.post("/predict", json=req, headers=auth_headers)
        assert resp.status_code == 200

    def test_predict_inactive_customer_403(self, client, auth_headers, valid_predict_request):
        """비활성 고객으로 예측 시 403을 반환한다."""
        cid = "C_INACT"
        _register_customer(client, auth_headers, cid)
        _register_consent(client, auth_headers, cid, "credit_inquiry")
        _register_consent(client, auth_headers, cid, "personal_info_collection")

        # 비활성화
        client.put(f"/customers/{cid}", json={"is_active": False}, headers=auth_headers)

        req = {"customer_id": cid}
        resp = client.post("/predict", json=req, headers=auth_headers)
        assert resp.status_code == 403
        assert resp.json()["error"] == "customer_inactive"

    def test_predict_db_unavailable_503(self, client, auth_headers, valid_predict_request):
        """DB 미연결 시 503을 반환한다."""
        req = valid_predict_request.copy()
        req["customer_id"] = "C_DB_DOWN"

        from scoring.api.dependencies import get_db
        from scoring.api.exceptions import ServiceUnavailableError
        from scoring.api.app import app

        def _failing_get_db():
            raise ServiceUnavailableError("DB connection unavailable")
            yield  # noqa: make it a generator

        app.dependency_overrides[get_db] = _failing_get_db
        try:
            resp = client.post("/predict", json=req, headers=auth_headers)
            assert resp.status_code == 503
            assert resp.json()["error"] == "service_unavailable"
        finally:
            app.dependency_overrides.pop(get_db, None)


class TestExceptionHandler:
    """글로벌 예외 핸들러 테스트."""

    def test_business_error_format(self, client, auth_headers):
        """비즈니스 예외가 일관된 형식으로 반환된다."""
        resp = client.get("/customers/NONEXISTENT_ERR_TEST", headers=auth_headers)
        assert resp.status_code == 404
        data = resp.json()
        assert "error" in data
        assert "detail" in data
        assert data["error"] == "customer_not_found"

    def test_validation_error_format(self, client, auth_headers):
        """입력 검증 에러가 일관된 형식으로 반환된다."""
        resp = client.post("/predict", json={"age": 35}, headers=auth_headers)
        assert resp.status_code == 422
        data = resp.json()
        assert "error" in data
        assert data["error"] == "validation_error"


class TestConsentTypes:
    """동의 유형 Pydantic 검증 테스트."""

    @pytest.mark.parametrize("consent_type", [
        "credit_inquiry",
        "personal_info_collection",
        "third_party_provision",
        "credit_info_usage",
        "automated_decision",
    ])
    def test_all_valid_consent_types(self, client, auth_headers, consent_type):
        """5종 동의 유형이 모두 허용된다."""
        cid = f"C_TYPE_{consent_type[:5].upper()}"
        _register_customer(client, auth_headers, cid)
        resp = _register_consent(client, auth_headers, cid, consent_type)
        assert resp.status_code == 201

    @pytest.mark.parametrize("channel", [
        "mobile_app", "web", "branch", "call_center", "api",
    ])
    def test_all_valid_channels(self, client, auth_headers, channel):
        """허용된 채널이 모두 동작한다."""
        cid = f"C_CH_{channel[:4].upper()}"
        _register_customer(client, auth_headers, cid)
        now = datetime.now(timezone.utc)
        resp = client.post(f"/customers/{cid}/consent", json={
            "consent_type": "credit_inquiry",
            "consented": True,
            "consented_at": now.isoformat(),
            "channel": channel,
        }, headers=auth_headers)
        assert resp.status_code == 201


class TestPredictFeatureFromDB:
    """predict API가 customer_id만으로 DB에서 피처를 조회하여 예측하는지 검증."""

    def test_predict_customer_id_only_200(self, client, auth_headers):
        """customer_id만 전송하여 정상 예측이 동작한다."""
        cid = "C_FEAT_OK"
        _register_customer(client, auth_headers, cid)
        from scoring.config import REQUIRED_CONSENT_TYPES_FOR_PREDICT
        for ct in REQUIRED_CONSENT_TYPES_FOR_PREDICT:
            _register_consent(client, auth_headers, cid, ct)

        resp = client.post("/predict", json={"customer_id": cid}, headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "probability_of_default" in data
        assert "risk_grade" in data
        assert "feature_contributions" in data

    def test_predict_stale_data_422(self, client, auth_headers):
        """피처 데이터가 30일 초과 시 422를 반환한다."""
        cid = "C_STALE"
        _register_customer(client, auth_headers, cid)
        _register_consent(client, auth_headers, cid, "credit_inquiry")
        _register_consent(client, auth_headers, cid, "personal_info_collection")

        # updated_at을 31일 전으로 수동 변경
        from scoring.db.connection import get_session_factory
        db = get_session_factory()()
        try:
            from scoring.db.models import Customer
            customer = db.query(Customer).filter(Customer.customer_id == cid).first()
            customer.updated_at = datetime.now(timezone.utc) - timedelta(days=31)
            db.commit()
        finally:
            db.close()

        resp = client.post("/predict", json={"customer_id": cid}, headers=auth_headers)
        assert resp.status_code == 422
        data = resp.json()
        assert data["error"] == "stale_data"

    def test_predict_incomplete_data_422(self, client, auth_headers):
        """피처 데이터에 None 필드가 있으면 422를 반환한다."""
        cid = "C_INCOMPLETE"
        # 피처 없이 고객 등록
        client.post("/customers", json={"customer_id": cid}, headers=auth_headers)
        from scoring.config import REQUIRED_CONSENT_TYPES_FOR_PREDICT
        for ct in REQUIRED_CONSENT_TYPES_FOR_PREDICT:
            _register_consent(client, auth_headers, cid, ct)

        resp = client.post("/predict", json={"customer_id": cid}, headers=auth_headers)
        assert resp.status_code == 422
        data = resp.json()
        assert data["error"] == "incomplete_data"
        assert "누락 필드" in data["detail"]
