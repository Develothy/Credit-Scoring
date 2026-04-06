"""
테스트 공통 설정

모듈 간 config 오염을 방지하기 위해 원본 설정값을 보존하고,
각 테스트 모듈 완료 후 자동 복원한다.
"""

import os
from pathlib import Path

import pytest

# 테스트 환경 표시
os.environ.setdefault("TESTING", "1")

import scoring.config as config

# 원본 설정값을 모듈 로드 시 캡처 (테스트 실행 전)
_ORIGINAL_CONFIG = {
    "MODEL_PATH": config.MODEL_PATH,
    "METADATA_PATH": config.METADATA_PATH,
    "DATABASE_URL": config.DATABASE_URL,
    "MODEL_VERSIONS_DIR": config.MODEL_VERSIONS_DIR,
    "SNAPSHOTS_DIR": config.SNAPSHOTS_DIR,
    "MODEL_DIR": config.MODEL_DIR,
    "API_KEYS": config.API_KEYS[:],
    "REQUIRED_CONSENT_TYPES_FOR_PREDICT": config.REQUIRED_CONSENT_TYPES_FOR_PREDICT[:],
}


@pytest.fixture(autouse=True, scope="module")
def _restore_config():
    """각 테스트 모듈 종료 후 config를 원본 값으로 복원한다."""
    yield
    for key, value in _ORIGINAL_CONFIG.items():
        setattr(config, key, value)
    # DB 엔진도 리셋하여 다음 모듈이 깨끗한 상태로 시작
    try:
        from scoring.db.connection import reset_engine
        reset_engine()
    except Exception:
        pass


@pytest.fixture(autouse=True, scope="function")
def _restore_config_per_test():
    """각 테스트 함수 종료 후에도 주요 config 복원한다."""
    original_keys = config.API_KEYS[:]
    original_consent = config.REQUIRED_CONSENT_TYPES_FOR_PREDICT[:]
    yield
    config.API_KEYS = original_keys
    config.REQUIRED_CONSENT_TYPES_FOR_PREDICT = original_consent
