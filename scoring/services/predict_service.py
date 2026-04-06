"""
예측 비즈니스 로직 서비스

동의 검증, 피처 조회, 데이터 신선도 체크, 예측 수행,
reason code 조립을 담당한다.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from scoring.api.exceptions import (
    ConsentRequiredError,
    CustomerInactiveError,
    CustomerNotFoundError,
    IncompleteDataError,
    StaleDataError,
)
from scoring.config import (
    CUSTOMER_DATA_FRESHNESS_DAYS,
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    CREDIT_INFO_CATEGORIES,
    REQUIRED_CONSENT_TYPES_FOR_PREDICT,
)
from scoring.ml.predictor import predict
from scoring.repositories.consent_log import check_consent_valid
from scoring.repositories.customer import get_customer_by_id

logger = logging.getLogger(__name__)


def validate_customer_for_prediction(
    db: Session,
    customer_id: str,
) -> Any:
    """
    예측 전 고객 검증을 수행한다.

    1. 고객 존재 확인
    2. 활성 상태 확인
    3. 데이터 신선도 확인
    4. 동의 검증

    Args:
        db: DB 세션
        customer_id: 고객 ID

    Returns:
        Customer 객체

    Raises:
        CustomerNotFoundError: 고객 없음
        CustomerInactiveError: 비활성 고객
        StaleDataError: 데이터 30일 초과
        ConsentRequiredError: 동의 없음/만료
    """
    customer = get_customer_by_id(db, customer_id)
    if customer is None:
        raise CustomerNotFoundError(customer_id)

    if not customer.is_active:
        raise CustomerInactiveError(customer_id)

    # 데이터 신선도 확인
    if customer.updated_at:
        now = datetime.now(timezone.utc)
        updated_at = customer.updated_at
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=timezone.utc)
        age_days = (now - updated_at).days
        if age_days > CUSTOMER_DATA_FRESHNESS_DAYS:
            raise StaleDataError(customer_id)

    # 동의 검증
    for consent_type in REQUIRED_CONSENT_TYPES_FOR_PREDICT:
        if not check_consent_valid(db, customer_id, consent_type):
            raise ConsentRequiredError(customer_id, consent_type)

    return customer


def extract_features(customer: Any) -> Dict[str, Any]:
    """
    Customer 객체에서 피처 데이터를 추출한다.

    Args:
        customer: Customer ORM 객체

    Returns:
        피처 dict

    Raises:
        IncompleteDataError: 필수 피처 누락
    """
    input_dict = {}
    missing_fields = []
    for field_name in FEATURE_COLUMNS:
        value = getattr(customer, field_name, None)
        if value is None:
            missing_fields.append(field_name)
        else:
            input_dict[field_name] = value

    if missing_fields:
        raise IncompleteDataError(missing_fields)

    return input_dict


def generate_reason_codes(
    feature_contributions: Dict[str, float],
) -> Tuple[List[Dict], Dict[str, float], List[str]]:
    """
    SHAP 기여도에서 Reason Code, 신용정보 종류별 반영 비중,
    사용된 신용정보 목록을 생성한다.

    신용정보법 제36조의2 자동화평가 설명의무 대응.

    Args:
        feature_contributions: 피처별 SHAP 기여도

    Returns:
        (reason_codes, credit_info_weights, used_credit_info)
    """
    # 상위 3개 피처 추출 (절대값 기준)
    sorted_features = sorted(
        feature_contributions.items(),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    top_features = sorted_features[:3]

    reason_codes = []
    for feature_name, contribution in top_features:
        desc = FEATURE_DESCRIPTIONS.get(feature_name, {})
        direction = "increase" if contribution > 0 else "decrease"

        if direction == "increase":
            description = desc.get(
                "increase_desc",
                f"{desc.get('name', feature_name)} value contributed to increased default probability",
            )
        else:
            description = desc.get(
                "decrease_desc",
                f"{desc.get('name', feature_name)} value contributed to decreased default probability",
            )

        reason_codes.append({
            "feature": feature_name,
            "direction": direction,
            "description": description,
            "contribution": round(contribution, 4),
        })

    # 신용정보 종류별 반영 비중 계산
    category_weights: Dict[str, float] = {cat: 0.0 for cat in CREDIT_INFO_CATEGORIES}
    total_abs = sum(abs(v) for v in feature_contributions.values())

    if total_abs > 0:
        for feature_name, contribution in feature_contributions.items():
            desc = FEATURE_DESCRIPTIONS.get(feature_name, {})
            category = desc.get("category", "신용거래능력 판단정보")
            if category in category_weights:
                category_weights[category] += abs(contribution)

        # 비중을 비율로 변환
        for cat in category_weights:
            category_weights[cat] = round(category_weights[cat] / total_abs, 4)

    # 사용된 신용정보 목록
    used_credit_info = [
        FEATURE_DESCRIPTIONS.get(f, {}).get("name", f)
        for f in feature_contributions.keys()
    ]

    return reason_codes, category_weights, used_credit_info
