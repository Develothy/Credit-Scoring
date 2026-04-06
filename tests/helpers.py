"""
테스트 공용 헬퍼

고객/동의 등록 등 반복되는 테스트 설정 로직을 중앙화한다.
"""

from datetime import datetime, timedelta, timezone


def setup_customer_consent(client, auth_headers, customer_id, consent_types=None):
    """
    헬퍼: 고객 등록 + 필수 동의 등록.

    Args:
        client: TestClient
        auth_headers: 인증 헤더 dict
        customer_id: 고객 ID
        consent_types: 등록할 동의 유형 목록. None이면 기본 필수 동의.
    """
    if consent_types is None:
        from scoring.config import REQUIRED_CONSENT_TYPES_FOR_PREDICT
        consent_types = REQUIRED_CONSENT_TYPES_FOR_PREDICT

    now = datetime.now(timezone.utc)
    # 고객 등록 (이미 존재하면 409 무시)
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
    # 동의 등록
    for consent_type in consent_types:
        client.post(f"/customers/{customer_id}/consent", json={
            "consent_type": consent_type,
            "consented": True,
            "consented_at": now.isoformat(),
            "expires_at": (now + timedelta(days=365)).isoformat(),
            "channel": "mobile_app",
            "consent_version": "v1.0",
        }, headers=auth_headers)


def setup_customer_consent_with_features(client, auth_headers, customer_id, features, consent_types=None):
    """
    헬퍼: 피처 데이터 포함하여 고객 등록 + 필수 동의 등록.
    """
    if consent_types is None:
        from scoring.config import REQUIRED_CONSENT_TYPES_FOR_PREDICT
        consent_types = REQUIRED_CONSENT_TYPES_FOR_PREDICT

    now = datetime.now(timezone.utc)
    body = {"customer_id": customer_id}
    body.update(features)
    client.post("/customers", json=body, headers=auth_headers)
    for consent_type in consent_types:
        client.post(f"/customers/{customer_id}/consent", json={
            "consent_type": consent_type,
            "consented": True,
            "consented_at": now.isoformat(),
            "expires_at": (now + timedelta(days=365)).isoformat(),
            "channel": "mobile_app",
            "consent_version": "v1.0",
        }, headers=auth_headers)
