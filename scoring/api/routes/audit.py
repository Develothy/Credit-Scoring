"""
감사 이력 조회 엔드포인트
"""

import logging
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from scoring.api.auth import verify_api_key
from scoring.api.dependencies import get_db
from scoring.api.schemas import (
    AuditConsentResponse,
    ConsentResponse,
    PredictionHistoryItem,
)
from scoring.repositories.consent_log import count_consents, get_consent_history
from scoring.repositories.prediction_log import get_prediction_history as get_history

logger = logging.getLogger(__name__)

router = APIRouter()


def _consent_to_response(log) -> ConsentResponse:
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


@router.get("/predictions/history", response_model=List[PredictionHistoryItem])
async def get_prediction_history(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    customer_id: Optional[str] = None,
    accessed_by: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """
    예측 이력을 조회한다 (감사용).

    금감원/ISMS-P 감사 시 특정 기간/고객의 전체 조회 이력 추출 가능.
    """
    start_dt = datetime.fromisoformat(start_date) if start_date else None
    end_dt = datetime.fromisoformat(end_date) if end_date else None

    logs = get_history(
        db=db,
        start_date=start_dt,
        end_date=end_dt,
        customer_id=customer_id,
        accessed_by=accessed_by,
        limit=limit,
        offset=offset,
    )

    return [
        PredictionHistoryItem(
            request_id=log.request_id,
            customer_id=log.customer_id,
            accessed_by=log.accessed_by,
            action_type=log.action_type,
            model_version=log.model_version,
            probability_of_default=log.probability_of_default,
            risk_grade=log.risk_grade,
            response_time_ms=log.response_time_ms,
            created_at=log.created_at.isoformat() if log.created_at else "",
        )
        for log in logs
    ]


@router.get("/audit/consents", response_model=AuditConsentResponse)
async def get_audit_consents(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    customer_id: Optional[str] = None,
    consent_type: Optional[str] = None,
    channel: Optional[str] = None,
    limit: int = 1000,
    offset: int = 0,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """
    감사용 동의 이력을 추출한다.

    금감원/ISMS-P 감사 시 전체 동의 이력을 기간별/고객별로 추출한다.
    """
    start_dt = datetime.fromisoformat(start_date) if start_date else None
    end_dt = datetime.fromisoformat(end_date) if end_date else None

    logs = get_consent_history(
        db=db,
        customer_id=customer_id,
        consent_type=consent_type,
        channel=channel,
        start_date=start_dt,
        end_date=end_dt,
        limit=limit,
        offset=offset,
    )
    total = count_consents(
        db=db,
        customer_id=customer_id,
        consent_type=consent_type,
        channel=channel,
        start_date=start_dt,
        end_date=end_dt,
    )

    return AuditConsentResponse(
        items=[_consent_to_response(log) for log in logs],
        total=total,
        limit=limit,
        offset=offset,
    )
