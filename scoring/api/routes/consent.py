"""
동의 관리 엔드포인트
"""

import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from scoring.api.auth import verify_api_key
from scoring.api.dependencies import get_db
from scoring.api.exceptions import BusinessError, CustomerNotFoundError
from scoring.api.schemas import (
    ConsentCreateRequest,
    ConsentHistoryResponse,
    ConsentResponse,
)
from scoring.repositories.consent_log import (
    count_consents,
    create_consent_log,
    get_consent_history,
)
from scoring.repositories.customer import get_customer_by_id

logger = logging.getLogger(__name__)

router = APIRouter()


def _consent_to_response(log, customer_id: str = None) -> ConsentResponse:
    """ConsentLog ORM 객체를 응답 스키마로 변환한다."""
    return ConsentResponse(
        id=log.id,
        customer_id=log.customer_id,
        consent_type=log.consent_type,
        consented=log.consented,
        consented_at=log.consented_at.isoformat() if log.consented_at else "",
        expires_at=log.expires_at.isoformat() if log.expires_at else None,
        channel=log.channel,
        consent_version=log.consent_version,
        registered_by=log.registered_by,
        evidence_ref=log.evidence_ref,
        created_at=log.created_at.isoformat() if log.created_at else "",
    )


@router.post("/customers/{customer_id}/consent", response_model=ConsentResponse, status_code=201)
async def create_consent_endpoint(
    customer_id: str,
    request_body: ConsentCreateRequest,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """동의 이력을 등록한다. 고객이 사전 등록되어 있어야 한다."""
    try:
        customer = get_customer_by_id(db, customer_id)
        if customer is None:
            raise CustomerNotFoundError(customer_id)

        consented_at = datetime.fromisoformat(request_body.consented_at)
        expires_at = (
            datetime.fromisoformat(request_body.expires_at)
            if request_body.expires_at
            else None
        )

        log = create_consent_log(
            db=db,
            customer_id=customer_id,
            consent_type=request_body.consent_type,
            consented=request_body.consented,
            consented_at=consented_at,
            expires_at=expires_at,
            channel=request_body.channel,
            consent_version=request_body.consent_version,
            ip_address=request_body.ip_address,
            registered_by=request_body.registered_by,
            evidence_ref=request_body.evidence_ref,
            note=request_body.note,
        )
        db.commit()
        return _consent_to_response(log, customer_id)
    except BusinessError:
        raise
    except Exception:
        db.rollback()
        raise


@router.get("/customers/{customer_id}/consent", response_model=ConsentHistoryResponse)
async def get_customer_consent_history(
    customer_id: str,
    consent_type: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """고객의 동의 이력을 조회한다. API Key 인증 필수."""
    logs = get_consent_history(
        db=db,
        customer_id=customer_id,
        consent_type=consent_type,
        limit=limit,
        offset=offset,
    )
    total = count_consents(
        db=db,
        customer_id=customer_id,
        consent_type=consent_type,
    )

    return ConsentHistoryResponse(
        customer_id=customer_id,
        consents=[_consent_to_response(log) for log in logs],
        total=total,
    )
