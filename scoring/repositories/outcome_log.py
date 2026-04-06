"""
outcome_logs 리포지토리

outcome 기록 및 조회를 담당한다.
백테스팅 실적 데이터의 CRUD를 수행한다.
"""

import logging
from typing import Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from scoring.db.models import OutcomeLog

logger = logging.getLogger(__name__)


def create_outcome_log(db: Session, outcome_data: Dict) -> OutcomeLog:
    """단건 outcome 기록."""
    log = OutcomeLog(**outcome_data)
    db.add(log)
    db.flush()
    logger.debug(
        "Outcome 기록: customer_id=%s, period=%s, default=%s",
        outcome_data.get("customer_id"),
        outcome_data.get("observation_period"),
        outcome_data.get("actual_default"),
    )
    return log


def create_outcome_logs_bulk(db: Session, outcomes: List[Dict]) -> int:
    """벌크 outcome 기록. 반환: 생성 건수."""
    if not outcomes:
        return 0
    logs = [OutcomeLog(**data) for data in outcomes]
    db.add_all(logs)
    db.flush()
    logger.info("Outcome 벌크 기록: %d건", len(logs))
    return len(logs)


def get_outcomes_by_model_and_period(
    db: Session,
    model_version: str,
    observation_period: Optional[str] = None,
) -> List[OutcomeLog]:
    """모델 버전 및 관측 기간 기준 outcome 조회."""
    query = db.query(OutcomeLog).filter(
        OutcomeLog.model_version == model_version,
    )
    if observation_period:
        query = query.filter(OutcomeLog.observation_period == observation_period)
    return query.all()


def get_outcomes_by_customer_ids(
    db: Session,
    customer_ids: List[str],
    model_version: Optional[str] = None,
    observation_period: Optional[str] = None,
) -> List[OutcomeLog]:
    """고객 ID 목록 기준 outcome 조회."""
    query = db.query(OutcomeLog).filter(
        OutcomeLog.customer_id.in_(customer_ids),
    )
    if model_version:
        query = query.filter(OutcomeLog.model_version == model_version)
    if observation_period:
        query = query.filter(OutcomeLog.observation_period == observation_period)
    return query.all()


def get_outcomes_for_backtest(
    db: Session,
    model_version: str,
    observation_period: str,
) -> List[Tuple]:
    """
    백테스트 리포트용 조회.
    Returns: [(predicted_pd, predicted_grade, actual_default), ...]
    """
    results = (
        db.query(
            OutcomeLog.predicted_pd,
            OutcomeLog.predicted_grade,
            OutcomeLog.actual_default,
        )
        .filter(
            OutcomeLog.model_version == model_version,
            OutcomeLog.observation_period == observation_period,
        )
        .all()
    )
    return results


def count_outcomes(
    db: Session,
    model_version: Optional[str] = None,
    observation_period: Optional[str] = None,
) -> int:
    """outcome 건수를 반환한다."""
    query = db.query(OutcomeLog)
    if model_version:
        query = query.filter(OutcomeLog.model_version == model_version)
    if observation_period:
        query = query.filter(OutcomeLog.observation_period == observation_period)
    return query.count()
