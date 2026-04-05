"""
API Key 인증 테스트

유효/무효 Key 검증, 인증 미들웨어 동작을 검증한다.
"""

import pytest
from fastapi import HTTPException

from scoring.api.auth import verify_api_key


class TestAPIKeyAuth:
    """API Key 인증 테스트."""

    @pytest.mark.asyncio
    async def test_valid_key(self):
        """유효한 API Key는 통과"""
        result = await verify_api_key("test-api-key-1")
        assert result == "test-api-key-1"

    @pytest.mark.asyncio
    async def test_invalid_key(self):
        """유효하지 않은 API Key는 401"""
        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key("invalid-key")
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_none_key(self):
        """API Key가 None��면 401"""
        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key(None)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_empty_key(self):
        """빈 문자열 API Key는 401"""
        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key("")
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_second_valid_key(self):
        """두 번째 유효 Key도 통과"""
        result = await verify_api_key("test-api-key-2")
        assert result == "test-api-key-2"
