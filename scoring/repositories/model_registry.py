"""
모델 레지스트리 리포지토리

모델 메타데이터/버전 CRUD, 활성 모델 전환(롤백) 로직을 담당한다.
Partial unique index로 is_active=TRUE가 최대 1개만 존재하도록 DB 레벨에서 보장한다.
"""

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from scoring.db.models import ModelRegistry

logger = logging.getLogger(__name__)


def get_next_version(db: Session) -> str:
    """다음 버전 문자열을 반환한다 (v1, v2, ...)."""
    latest = db.query(ModelRegistry).order_by(ModelRegistry.id.desc()).first()
    if latest is None:
        return "v1"
    # 현재 최대 버전 번호 + 1
    try:
        current_num = int(latest.version.lstrip("v"))
    except (ValueError, AttributeError):
        current_num = latest.id
    return f"v{current_num + 1}"


def register_model(
    db: Session,
    version: str,
    algorithm: str,
    hyperparameters: dict,
    features: list,
    metrics: dict,
    feature_importance: dict,
    model_file_path: str,
    clip_bounds: dict = None,
    snapshot_id: int = None,
    data_count: int = 0,
    trained_at: datetime = None,
) -> ModelRegistry:
    """
    새 모델 버전을 등록한다.

    Args:
        version: 모델 버전 (예: "v1")
        algorithm: 알고리즘 이름
        hyperparameters: 하이퍼파라미터
        features: 사용된 피처 목록
        metrics: 성능 지표
        feature_importance: 피처 중요도
        model_file_path: 모델 파일 경로
        clip_bounds: 전처리 클리핑 범위
        snapshot_id: 데이터 스냅샷 ID
        data_count: 학습 데이터 건수
        trained_at: 학습 완료 일시

    Returns:
        생성된 ModelRegistry 인스턴스
    """
    if trained_at is None:
        trained_at = datetime.now(timezone.utc)

    model_record = ModelRegistry(
        version=version,
        algorithm=algorithm,
        hyperparameters=hyperparameters,
        features=features,
        metrics=metrics,
        feature_importance=feature_importance,
        model_file_path=model_file_path,
        clip_bounds=clip_bounds,
        snapshot_id=snapshot_id,
        data_count=data_count,
        is_active=False,
        status="trained",
        trained_at=trained_at,
    )
    db.add(model_record)
    db.flush()

    logger.info("모델 등록: %s (알고리즘=%s, 데이터=%d건)", version, algorithm, data_count)
    return model_record


def activate_model(db: Session, version: str) -> Optional[ModelRegistry]:
    """
    특정 버전의 모델을 서빙 모델로 활성화한다.

    기존 활성 모델을 비활성화하고 지정된 버전을 활성화한다.
    트랜잭션 내에서 원자적으로 수행된다.

    Args:
        version: 활성화할 모델 버전

    Returns:
        활성화된 ModelRegistry 인스턴스, 실패 시 None
    """
    target = db.query(ModelRegistry).filter(ModelRegistry.version == version).first()
    if not target:
        logger.error("모델 버전 '%s'를 찾을 수 없습니다", version)
        return None

    # 기존 활성 모델 비활성화
    current_active = db.query(ModelRegistry).filter(ModelRegistry.is_active == True).first()
    if current_active:
        current_active.is_active = False
        current_active.status = "archived" if current_active.status == "active" else current_active.status
        db.flush()  # 비활성화를 먼저 flush하여 partial unique index 충돌 방지
        logger.info("기존 활성 모델 비활성화: %s", current_active.version)

    # 대상 모델 활성화
    target.is_active = True
    target.status = "active"
    target.activated_at = datetime.now(timezone.utc)
    db.flush()

    logger.info("모델 활성화: %s", version)
    return target


def get_active_model(db: Session) -> Optional[ModelRegistry]:
    """현재 활성화된 (서빙 중인) 모델을 반환한다."""
    return db.query(ModelRegistry).filter(ModelRegistry.is_active == True).first()


def get_model_by_version(db: Session, version: str) -> Optional[ModelRegistry]:
    """특정 버전의 모델을 조회한다."""
    return db.query(ModelRegistry).filter(ModelRegistry.version == version).first()


def list_models(db: Session) -> List[ModelRegistry]:
    """전체 모델 버전 목록을 반환한다 (최신순)."""
    return db.query(ModelRegistry).order_by(ModelRegistry.created_at.desc()).all()


def get_model_count(db: Session) -> int:
    """등록된 모델 수를 반환한다."""
    return db.query(ModelRegistry).count()
