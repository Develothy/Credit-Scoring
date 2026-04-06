"""
FastAPI 의존성 주입 헬퍼

ModelContainer, DB 세션 등 공용 DI 함수를 제공한다.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, Optional

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from scoring.api.exceptions import ServiceUnavailableError

logger = logging.getLogger(__name__)


@dataclass
class ModelContainer:
    """
    모델, 메타데이터, Predictor를 하나의 컨텍스트로 관리한다.

    모델 전환 시 새 ModelContainer를 생성한 뒤 원자적으로 교체한다.
    """
    model: Any = None
    metadata: Optional[Dict[str, Any]] = None
    model_version: Optional[str] = None
    predictor: Any = None  # Predictor 인스턴스 (DI용)

    @property
    def is_loaded(self) -> bool:
        """모델이 로드되었는지 확인한다."""
        return self.model is not None


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI 의존성 주입용 DB 세션 제너레이터.

    DB 연결 실패 시 ServiceUnavailableError를 발생시킨다.
    """
    try:
        from scoring.db.connection import get_session_factory
        session_factory = get_session_factory()
        db = session_factory()
    except Exception as e:
        logger.error("DB session creation failed: %s", e)
        raise ServiceUnavailableError("DB connection unavailable")

    try:
        yield db
    finally:
        db.close()


def get_model_container(request: Request) -> ModelContainer:
    """app.state에서 ModelContainer를 가져온다."""
    container = getattr(request.app.state, "model_container", None)
    if container is None:
        raise ServiceUnavailableError("Model not loaded")
    return container
