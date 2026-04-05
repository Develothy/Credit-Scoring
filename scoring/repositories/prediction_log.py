"""
예측 이력 리포지토리 (append-only)

prediction_logs 테이블에 대한 INSERT 및 조회만 수행한다.
DELETE/UPDATE 쿼리는 이 모듈에 존재하지 않으며,
DB 레벨 TRIGGER로도 차단된다.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.orm import Session

from scoring.db.models import PredictionLog

logger = logging.getLogger(__name__)


def create_prediction_log(
    db: Session,
    customer_id: str = None,
    accessed_by: str = "unknown",
    action_type: str = "predict",
    model_version: str = "unknown",
    input_data: dict = None,
    probability_of_default: float = 0.0,
    risk_grade: str = "UNKNOWN",
    feature_contributions: dict = None,
    response_time_ms: int = 0,
    client_ip: str = None,
) -> PredictionLog:
    """
    예측 이력을 기록한다 (INSERT only).

    Args:
        customer_id: 고객 식별자 (옵션)
        accessed_by: API 호출 주체 (API Key)
        action_type: 수행업무 구분
        model_version: 사용된 모델 버전
        input_data: 입력 데이터
        probability_of_default: 예측 PD
        risk_grade: 예측 등급
        feature_contributions: SHAP 기여도
        response_time_ms: 응답 소요 시간 (ms)
        client_ip: 클라이언트 IP

    Returns:
        생성된 PredictionLog 인스턴스
    """
    log = PredictionLog(
        request_id=str(uuid.uuid4()),
        customer_id=customer_id,
        accessed_by=accessed_by,
        action_type=action_type,
        model_version=model_version,
        input_data=input_data or {},
        probability_of_default=probability_of_default,
        risk_grade=risk_grade,
        feature_contributions=feature_contributions or {},
        response_time_ms=response_time_ms,
        client_ip=client_ip,
    )
    db.add(log)
    db.flush()

    logger.info(
        "예측 이력 저장: request_id=%s, model=%s, PD=%.4f, accessed_by=%s",
        log.request_id, model_version, probability_of_default, accessed_by,
    )
    return log


def get_prediction_history(
    db: Session,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    customer_id: Optional[str] = None,
    accessed_by: Optional[str] = None,
    model_version: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> List[PredictionLog]:
    """
    예측 이력을 조회한다 (감사용).

    Args:
        start_date: 조회 시작일
        end_date: 조회 종료일
        customer_id: 고객 ID 필터
        accessed_by: 접속자 필터
        model_version: 모델 버전 필터
        limit: 조회 건수 제한
        offset: 조회 시작 위치

    Returns:
        PredictionLog 목록
    """
    query = db.query(PredictionLog)

    if start_date:
        query = query.filter(PredictionLog.created_at >= start_date)
    if end_date:
        query = query.filter(PredictionLog.created_at <= end_date)
    if customer_id:
        query = query.filter(PredictionLog.customer_id == customer_id)
    if accessed_by:
        query = query.filter(PredictionLog.accessed_by == accessed_by)
    if model_version:
        query = query.filter(PredictionLog.model_version == model_version)

    return (
        query.order_by(PredictionLog.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def count_predictions(
    db: Session,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> int:
    """예측 이력 건수를 반환한다."""
    query = db.query(PredictionLog)
    if start_date:
        query = query.filter(PredictionLog.created_at >= start_date)
    if end_date:
        query = query.filter(PredictionLog.created_at <= end_date)
    return query.count()
