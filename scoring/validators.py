"""
공용 입력 데이터 검증 유틸리티

config.VALIDATION_RULES 기반으로 필드 값의 유효성을 검증한다.
Pydantic 모델과 서비스 계층에서 재사용 가능하다.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from scoring.config import VALIDATION_RULES

logger = logging.getLogger(__name__)


def validate_field(field_name: str, value: Any, rules: Optional[Dict] = None) -> Tuple[bool, Optional[str]]:
    """
    단일 필드의 유효성을 검증한다.

    Args:
        field_name: 필드명
        value: 검증할 값
        rules: 검증 규칙 dict. None이면 VALIDATION_RULES에서 조회.

    Returns:
        (유효 여부, 에러 메시지 또는 None)
    """
    if rules is None:
        rules = VALIDATION_RULES.get(field_name)

    if rules is None:
        return True, None

    if value is None:
        return True, None  # Optional 필드는 None 허용

    # min 검증
    if "min" in rules and value < rules["min"]:
        return False, f"{field_name}: must be >= {rules['min']} (got {value})"

    # max 검증
    if "max" in rules and value > rules["max"]:
        return False, f"{field_name}: must be <= {rules['max']} (got {value})"

    # min_exclusive 검증 (초과)
    if "min_exclusive" in rules and value <= rules["min_exclusive"]:
        return False, f"{field_name}: must be > {rules['min_exclusive']} (got {value})"

    # max_exclusive 검증 (미만)
    if "max_exclusive" in rules and value >= rules["max_exclusive"]:
        return False, f"{field_name}: must be < {rules['max_exclusive']} (got {value})"

    return True, None


def validate_customer_data(data: Dict[str, Any]) -> List[str]:
    """
    고객 데이터의 전체 필드를 검증한다.

    Args:
        data: 고객 데이터 dict

    Returns:
        에러 메시지 목록 (빈 리스트이면 유효)
    """
    errors = []
    for field_name, value in data.items():
        if value is None:
            continue
        valid, message = validate_field(field_name, value)
        if not valid:
            errors.append(message)
    return errors
