"""
SQLAlchemy 엔진/세션 관리 모듈

DB 연결 생성, 세션 팩토리, 의존성 주입용 제너레이터를 제공한다.
"""

import logging
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

import scoring.config as _config

logger = logging.getLogger(__name__)

# 엔진과 세션 팩토리 (지연 초기화)
_engine = None
_SessionLocal = None


def get_engine(url: str = None):
    """SQLAlchemy 엔진을 반환한다. 최초 호출 시 생성된다."""
    global _engine
    if url is not None:
        # 명시적 URL이 주어지면 새 엔진 생성 (테스트 등)
        engine = create_engine(url, echo=False)
        _setup_sqlite_fk(engine, url)
        return engine
    if _engine is None:
        _engine = create_engine(_config.DATABASE_URL, echo=False, pool_pre_ping=True)
        logger.info("DB 엔진 생성 완료: %s", _config.DATABASE_URL.split("@")[-1] if "@" in _config.DATABASE_URL else _config.DATABASE_URL)
    return _engine


def _setup_sqlite_fk(engine, url: str):
    """SQLite 사용 시 FK 제약을 활성화한다."""
    if "sqlite" in url:
        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()


def get_session_factory(engine=None):
    """세션 팩토리를 반환한다."""
    global _SessionLocal
    if engine is not None:
        return sessionmaker(bind=engine, autocommit=False, autoflush=False)
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), autocommit=False, autoflush=False)
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI 의존성 주입용 DB 세션 제너레이터.

    DB 연결 실패 시 ServiceUnavailableError를 발생시킨다.
    """
    try:
        session_factory = get_session_factory()
        db = session_factory()
    except Exception as e:
        logger.error("DB session creation failed: %s", e)
        from scoring.api.exceptions import ServiceUnavailableError
        raise ServiceUnavailableError("DB connection unavailable")

    try:
        yield db
    finally:
        db.close()


def reset_engine():
    """엔진을 리셋한다 (테스트용)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
