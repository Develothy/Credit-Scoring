"""
테스트 공통 설정

모듈 간 config 오염을 방지하기 위해 원본 설정값을 보존하고,
각 테스트 모듈 완료 후 자동 복원한다.
"""

from pathlib import Path

import pytest

import scoring.config as config

# 원본 설정값을 모듈 로드 시 캡처 (테스트 실행 전)
_ORIGINAL_CONFIG = {
    "MODEL_PATH": config.MODEL_PATH,
    "METADATA_PATH": config.METADATA_PATH,
    "DATABASE_URL": config.DATABASE_URL,
    "MODEL_VERSIONS_DIR": config.MODEL_VERSIONS_DIR,
    "SNAPSHOTS_DIR": config.SNAPSHOTS_DIR,
    "MODEL_DIR": config.MODEL_DIR,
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
