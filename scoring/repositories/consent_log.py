"""
동의 이력 리포지토리 (append-only)

consent_logs 테이블에 대한 INSERT 및 조회만 수행한다.
DELETE/UPDATE 쿼리는 이 모듈에 존재하지 않으며,
DB 레벨 TRIGGER로도 차단된다.
"""

import logging
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.orm import Session

from scoring.db.models import ConsentLog

logger = logging.getLogger(__name__)


def create_consent_log(
    db: Session,
    customer_id: str,
    consent_type: str,
    consented: bool,
    consented_at: datetime,
    channel: str,
    expires_at: datetime = None,
    consent_version: str = None,
    ip_address: str = None,
    registered_by: str = None,
    evidence_ref: str = None,
    note: str = None,
) -> ConsentLog:
    """
    동의 이력을 기록한다 (INSERT only).

    Args:
        customer_id: 고객 식별자
        consent_type: 동의 유형
        consented: 동의 여부 (TRUE=동의, FALSE=철회)
        consented_at: 동의/철회 일시
        channel: 동의 채널
        expires_at: 동의 만료일 (NULL이면 무기한)
        consent_version: 동의서 버전
        ip_address: 동의 시 IP 주소
        registered_by: 등록자 식별 정보
        evidence_ref: 동의 증빙 원본 참조
        note: 비고

    Returns:
        생성된 ConsentLog 인스턴스
    """
    log = ConsentLog(
        customer_id=customer_id,
        consent_type=consent_type,
        consented=consented,
        consented_at=consented_at,
        expires_at=expires_at,
        channel=channel,
        consent_version=consent_version,
        ip_address=ip_address,
        registered_by=registered_by,
        evidence_ref=evidence_ref,
        note=note,
    )
    db.add(log)
    db.flush()

    logger.info(
        "동의 이력 저장: customer_id=%s, type=%s, consented=%s",
        customer_id, consent_type, consented,
    )
    return log


def get_latest_consent(
    db: Session,
    customer_id: str,
    consent_type: str,
) -> Optional[ConsentLog]:
    """
    특정 고객/동의유형의 최신 동의 레코드를 반환한다.
    ORDER BY id DESC를 사용하여 경합 조건을 방지한다 (REG-5).

    Args:
        customer_id: 고객 식별자
        consent_type: 동의 유형

    Returns:
        최신 ConsentLog 또는 None
    """
    return (
        db.query(ConsentLog)
        .filter(
            ConsentLog.customer_id == customer_id,
            ConsentLog.consent_type == consent_type,
        )
        .order_by(ConsentLog.id.desc())
        .first()
    )


def check_consent_valid(
    db: Session,
    customer_id: str,
    consent_type: str,
) -> bool:
    """
    해당 고객의 특정 동의가 유효한지 판정한다.

    판정 기준:
    1. consent_type에 해당하는 최신 레코드(id DESC)를 조회
    2. consented == TRUE인지 확인 (FALSE면 철회 상태)
    3. expires_at이 NULL이면 무기한 유효
    4. expires_at이 현재 시각보다 미래이면 유효

    Args:
        customer_id: 고객 식별자
        consent_type: 동의 유형

    Returns:
        유효 여부 (True=유효, False=무효/없음/만료)
    """
    latest = get_latest_consent(db, customer_id, consent_type)

    if latest is None:
        return False

    if not latest.consented:
        return False

    if latest.expires_at is not None:
        now = datetime.now(timezone.utc)
        expires = latest.expires_at
        # timezone-aware 비교를 보장한다.
        # SQLite는 timezone 정보를 보존하지 않으므로 naive datetime이 반환될 수 있다.
        # 이 경우 DB에 저장된 값이 UTC 기준임을 전제하고 UTC tzinfo를 부여한다.
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires < now:
            return False

    return True


def check_consents_bulk(
    db: Session,
    customer_ids: List[str],
    consent_types: List[str],
) -> dict:
    """
    복수 고객의 동의 상태를 벌크 조회한다.

    Args:
        customer_ids: 고객 ID 목록
        consent_types: 동의 유형 목록

    Returns:
        {customer_id: {consent_type: bool}} 형태의 dict
    """
    result = {cid: {ct: False for ct in consent_types} for cid in customer_ids}

    for cid in customer_ids:
        for ct in consent_types:
            result[cid][ct] = check_consent_valid(db, cid, ct)

    return result


def get_consent_history(
    db: Session,
    customer_id: str = None,
    consent_type: str = None,
    channel: str = None,
    start_date: datetime = None,
    end_date: datetime = None,
    limit: int = 100,
    offset: int = 0,
) -> List[ConsentLog]:
    """
    동의 이력을 조회한다 (감사용).

    Args:
        customer_id: 고객 ID 필터
        consent_type: 동의 유형 필터
        channel: 채널 필터
        start_date: 조회 시작일
        end_date: 조회 종료일
        limit: 조회 건수 제한
        offset: 조회 시작 위치

    Returns:
        ConsentLog 목록
    """
    query = db.query(ConsentLog)

    if customer_id:
        query = query.filter(ConsentLog.customer_id == customer_id)
    if consent_type:
        query = query.filter(ConsentLog.consent_type == consent_type)
    if channel:
        query = query.filter(ConsentLog.channel == channel)
    if start_date:
        query = query.filter(ConsentLog.consented_at >= start_date)
    if end_date:
        query = query.filter(ConsentLog.consented_at <= end_date)

    return (
        query.order_by(ConsentLog.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def count_consents(
    db: Session,
    customer_id: str = None,
    consent_type: str = None,
    channel: str = None,
    start_date: datetime = None,
    end_date: datetime = None,
) -> int:
    """동의 이력 건수를 반환한다."""
    query = db.query(ConsentLog)
    if customer_id:
        query = query.filter(ConsentLog.customer_id == customer_id)
    if consent_type:
        query = query.filter(ConsentLog.consent_type == consent_type)
    if channel:
        query = query.filter(ConsentLog.channel == channel)
    if start_date:
        query = query.filter(ConsentLog.consented_at >= start_date)
    if end_date:
        query = query.filter(ConsentLog.consented_at <= end_date)
    return query.count()
