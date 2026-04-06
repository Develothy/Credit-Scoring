"""
API Key 인증 미들웨어

ISMS-P 2.5.1(사용자 인증) 최소 요건을 충족하기 위해
HTTP 헤더 X-API-Key 기반 인증을 구현한다.

API Key 비교 시 hmac.compare_digest()를 사용하여 timing attack을 방지한다.
"""

import hmac
import logging

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from scoring.config import API_KEYS

logger = logging.getLogger(__name__)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    """
    API Key를 검증하고 접속자 식별자를 반환한다.

    Args:
        api_key: X-API-Key 헤더 값

    Returns:
        검증된 API Key (accessed_by 필드에 기록)

    Raises:
        HTTPException: 유효하지 않은 API Key인 경우 401
    """
    if api_key is None:
        logger.warning("API Key not provided")
        raise HTTPException(status_code=401, detail="API Key가 필요합니다")

    # timing-safe comparison to prevent timing attacks
    for valid_key in API_KEYS:
        if hmac.compare_digest(api_key, valid_key):
            return api_key

    logger.warning("Invalid API Key: %s...", api_key[:8] if len(api_key) > 8 else api_key)
    raise HTTPException(status_code=401, detail="Invalid API Key")
