"""
API 서버 모듈

FastAPI 앱 인스턴스 생성, 라우터 등록, 미들웨어/예외 핸들러 설정을 담당한다.
개별 엔드포인트는 routes/ 하위 모듈로 분리되어 있다.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import scoring.config as _config
from scoring.api.dependencies import ModelContainer
from scoring.api.exceptions import BusinessError
from scoring.api.routes import audit, consent, customers, models, predict
from scoring.api.schemas import HealthResponse
from scoring.ml.predictor import load_metadata, load_model

logger = logging.getLogger(__name__)

# Rate Limiter
limiter = Limiter(key_func=get_remote_address)


def _try_init_db():
    """DB 초기화를 시도한다. 실패해도 서버는 기동된다."""
    try:
        from scoring.db.connection import get_engine, get_session_factory
        from scoring.db.models import Base
        engine = get_engine()
        Base.metadata.create_all(bind=engine)

        SessionLocal = get_session_factory(engine)
        db = SessionLocal()
        try:
            from scoring.repositories.feature_store import register_default_features
            register_default_features(db)
        finally:
            db.close()

        logger.info("DB initialization completed")
    except Exception as e:
        logger.warning("DB initialization failed (server continues): %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작 시 모델과 메타데이터를 1회 로드한다."""
    from scoring.ml.predictor import Predictor
    container = ModelContainer()
    container.predictor = Predictor()
    try:
        container.model = load_model(str(_config.MODEL_PATH), predictor=container.predictor)
        container.metadata = load_metadata(str(_config.METADATA_PATH))
        container.model_version = container.metadata.get("version", "unknown")
        logger.info("Server started: model loaded (version=%s)", container.model_version)
    except FileNotFoundError as e:
        logger.error("Model load failed: %s", e)
        raise

    app.state.model_container = container
    _try_init_db()

    yield
    logger.info("Server shutdown")


app = FastAPI(
    title="개인 신용 부도 예측 API (CSS 모델)",
    description="LightGBM + SHAP 기반 부도 확률 예측 및 설명",
    version="3.0.0",
    lifespan=lifespan,
)

# ── 미들웨어 ──────────────────────────────────────────────
app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=_config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 예외 핸들러 ──────────────────────────────────────────
@app.exception_handler(BusinessError)
async def business_error_handler(request: Request, exc: BusinessError):
    """비즈니스 예외를 일관된 형식으로 변환한다."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.error_code,
            "detail": exc.detail,
        },
    )


@app.exception_handler(RequestValidationError)
async def custom_validation_handler(request, exc):
    """SPEC이 요구하는 422 에러 응답 형식으로 변환한다."""
    first_error = exc.errors()[0]
    field = first_error["loc"][-1]
    msg = first_error["msg"]
    return JSONResponse(
        status_code=422,
        content={"error": "validation_error", "detail": f"{field}: {msg}"},
    )


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    """Rate Limit 초과 시 429 응답을 반환한다."""
    return JSONResponse(
        status_code=429,
        content={"error": "rate_limit_exceeded", "detail": "Too many requests"},
    )


# ── 라우터 등록 ──────────────────────────────────────────
app.include_router(predict.router)
app.include_router(customers.router)
app.include_router(consent.router)
app.include_router(models.router)
app.include_router(audit.router)


# ── Health 엔드포인트 (인증 불필요) ───────────────────────
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """서버 상태 확인. 모델 로드 여부 및 메타정보를 반환한다. 인증 불필요."""
    container = getattr(app.state, "model_container", None)
    if container is None or not container.is_loaded:
        return HealthResponse(status="unhealthy", model_loaded=False)

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_version=container.model_version,
        trained_at=container.metadata.get("trained_at") if container.metadata else None,
        validation_auc=container.metadata.get("metrics", {}).get("validation_auc") if container.metadata else None,
        algorithm=container.metadata.get("algorithm") if container.metadata else None,
    )
