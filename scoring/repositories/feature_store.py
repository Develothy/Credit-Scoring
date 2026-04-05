"""
피처 스토어 리포지토리

피처 정의 CRUD 및 변경 이력 기록을 담당한다.
"""

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from scoring.db.models import FeatureChangeLog, FeatureDefinition

logger = logging.getLogger(__name__)


def create_feature_definition(
    db: Session,
    feature_name: str,
    feature_type: str,
    data_type: str,
    description: str = None,
    derivation_logic: str = None,
    fss_category: str = None,
    validation_rule: dict = None,
    changed_by: str = "system",
) -> FeatureDefinition:
    """
    피처 정의를 생성한다.

    이미 존재하는 feature_name인 경우 기존 레코드를 반환한다.
    생성 시 feature_change_logs에 'created' 이력을 기록한다.
    """
    existing = db.query(FeatureDefinition).filter(
        FeatureDefinition.feature_name == feature_name
    ).first()

    if existing:
        logger.debug("피처 '%s'는 이미 존재합니다", feature_name)
        return existing

    feature = FeatureDefinition(
        feature_name=feature_name,
        feature_type=feature_type,
        data_type=data_type,
        description=description,
        derivation_logic=derivation_logic,
        fss_category=fss_category,
        validation_rule=validation_rule,
    )
    db.add(feature)
    db.flush()

    # 변경 이력 기록
    change_log = FeatureChangeLog(
        feature_name=feature_name,
        change_type="created",
        new_value={
            "feature_type": feature_type,
            "data_type": data_type,
            "description": description,
            "fss_category": fss_category,
        },
        changed_by=changed_by,
    )
    db.add(change_log)

    logger.info("피처 정의 생성: %s (%s)", feature_name, feature_type)
    return feature


def update_feature_definition(
    db: Session,
    feature_name: str,
    updates: Dict,
    changed_by: str = "system",
) -> Optional[FeatureDefinition]:
    """
    피처 정의를 수정하고 변경 이력을 기록한다.
    """
    feature = db.query(FeatureDefinition).filter(
        FeatureDefinition.feature_name == feature_name
    ).first()

    if not feature:
        logger.warning("피처 '%s'를 찾을 수 없습니다", feature_name)
        return None

    # 변경 전 상태 기록
    old_value = {
        "feature_type": feature.feature_type,
        "data_type": feature.data_type,
        "description": feature.description,
        "is_active": feature.is_active,
    }

    # 업데이트 적용
    for key, value in updates.items():
        if hasattr(feature, key):
            setattr(feature, key, value)

    feature.updated_at = datetime.now(timezone.utc)

    # 변경 이력 기록
    change_log = FeatureChangeLog(
        feature_name=feature_name,
        change_type="updated",
        old_value=old_value,
        new_value=updates,
        changed_by=changed_by,
    )
    db.add(change_log)

    logger.info("피처 정의 수정: %s", feature_name)
    return feature


def deactivate_feature(
    db: Session,
    feature_name: str,
    changed_by: str = "system",
) -> Optional[FeatureDefinition]:
    """피처를 비활성화하고 이력을 기록한다."""
    feature = db.query(FeatureDefinition).filter(
        FeatureDefinition.feature_name == feature_name
    ).first()

    if not feature:
        return None

    feature.is_active = False
    feature.updated_at = datetime.now(timezone.utc)

    change_log = FeatureChangeLog(
        feature_name=feature_name,
        change_type="deactivated",
        old_value={"is_active": True},
        new_value={"is_active": False},
        changed_by=changed_by,
    )
    db.add(change_log)

    logger.info("피처 비활성화: %s", feature_name)
    return feature


def get_active_features(db: Session) -> List[FeatureDefinition]:
    """활성화된 피처 정의 목록을 반환한다."""
    return db.query(FeatureDefinition).filter(
        FeatureDefinition.is_active == True
    ).all()


def get_feature_by_name(db: Session, feature_name: str) -> Optional[FeatureDefinition]:
    """피처명으로 피처 정의를 조회한다."""
    return db.query(FeatureDefinition).filter(
        FeatureDefinition.feature_name == feature_name
    ).first()


def get_all_features(db: Session) -> List[FeatureDefinition]:
    """전체 피처 정의 목록을 반환한다."""
    return db.query(FeatureDefinition).all()


def get_change_logs(
    db: Session,
    feature_name: str = None,
    limit: int = 100,
) -> List[FeatureChangeLog]:
    """피처 변경 이력을 조회한다."""
    query = db.query(FeatureChangeLog)
    if feature_name:
        query = query.filter(FeatureChangeLog.feature_name == feature_name)
    return query.order_by(FeatureChangeLog.created_at.desc()).limit(limit).all()


def register_default_features(db: Session) -> int:
    """
    config.py의 FEATURE_COLUMNS + DERIVED_FEATURES를 피처 정의로 자동 등록한다.
    없는 경우에만 생성한다.

    Returns:
        새로 생성된 피처 수
    """
    from scoring.config import DERIVED_FEATURES, FEATURE_COLUMNS, VALIDATION_RULES

    # 원본 피처 정의 매핑
    raw_feature_defs = {
        "age": {"data_type": "int", "fss_category": "인구통계", "description": "나이 (18~100)"},
        "income": {"data_type": "float", "fss_category": "상환능력", "description": "월 소득"},
        "employment_years": {"data_type": "int", "fss_category": "직업안정성", "description": "근속연수 (대리변수)"},
        "loan_amount": {"data_type": "float", "fss_category": "대출구조", "description": "대출 금액"},
        "loan_term": {"data_type": "int", "fss_category": "대출구조", "description": "대출 기간 (월)"},
        "credit_history_length": {"data_type": "int", "fss_category": "신용거래기간", "description": "신용거래 기간 (년)"},
        "late_payment_count": {"data_type": "int", "fss_category": "연체정보", "description": "연체 횟수"},
    }

    # 파생 피처 정의 매핑
    derived_feature_defs = {
        "debt_to_income_ratio": {"fss_category": "상환능력", "description": "DTI (loan_amount / income)", "derivation_logic": "loan_amount / income"},
        "monthly_payment_ratio": {"fss_category": "상환능력", "description": "월 소득 대비 월 상환 부담", "derivation_logic": "(loan_amount / loan_term) / (income / 12)"},
        "credit_age_ratio": {"fss_category": "신용거래기간", "description": "연령 대비 신용거래 기간", "derivation_logic": "credit_history_length / age"},
        "late_payment_rate": {"fss_category": "연체정보", "description": "거래기간 대비 연체 빈도", "derivation_logic": "late_payment_count / credit_history_length"},
        "employment_stability": {"fss_category": "직업안정성", "description": "경제활동 가능 기간 대비 근속 비율", "derivation_logic": "employment_years / (age - 18)"},
        "loan_intensity": {"fss_category": "대출구조", "description": "월 상환 규모", "derivation_logic": "loan_amount / loan_term"},
    }

    created_count = 0

    for name in FEATURE_COLUMNS:
        defs = raw_feature_defs.get(name, {"data_type": "float", "fss_category": None, "description": None})
        feat = create_feature_definition(
            db,
            feature_name=name,
            feature_type="raw",
            data_type=defs["data_type"],
            description=defs.get("description"),
            fss_category=defs.get("fss_category"),
            validation_rule=VALIDATION_RULES.get(name),
            changed_by="system_init",
        )
        if feat and feat.id is None:
            created_count += 1

    for name in DERIVED_FEATURES:
        defs = derived_feature_defs.get(name, {"fss_category": None, "description": None, "derivation_logic": None})
        feat = create_feature_definition(
            db,
            feature_name=name,
            feature_type="derived",
            data_type="float",
            description=defs.get("description"),
            derivation_logic=defs.get("derivation_logic"),
            fss_category=defs.get("fss_category"),
            changed_by="system_init",
        )
        if feat and feat.id is None:
            created_count += 1

    db.commit()
    logger.info("기본 피처 정의 등록 완료 (신규 %d건)", created_count)
    return created_count
