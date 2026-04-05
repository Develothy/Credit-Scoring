"""
API 서버 모듈

학습된 모델을 로드하여 HTTP 요청에 대해
부도 확률, risk_grade, SHAP 기반 피처 기여도를 반환하는 REST API를 제공한다.

확장:
- API Key 인증 (X-API-Key 헤더)
- 예측 이력 저장 (prediction_logs)
- 모델 버전 관리 API
- 감사 이력 조회 API
"""

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from scoring.api.auth import verify_api_key
import scoring.config as _config
from scoring.config import (
    ALLOWED_CONSENT_CHANNELS,
    ALLOWED_CONSENT_TYPES,
    CUSTOMER_DATA_FRESHNESS_DAYS,
    FEATURE_COLUMNS,
    REQUIRED_CONSENT_TYPES_FOR_PREDICT,
    VALIDATION_RULES,
)
from scoring.api.exceptions import (
    BusinessError,
    ConsentRequiredError,
    CustomerInactiveError,
    CustomerNotFoundError,
    ServiceUnavailableError,
    StaleDataError,
    IncompleteDataError,
)
from scoring.ml.predictor import load_metadata, load_model, predict

logger = logging.getLogger(__name__)

# ── 전역 상태 ──────────────────────────────────────────────
_model = None
_metadata = None
_model_version = None


def _try_init_db():
    """DB 초기화를 시도한다. 실패해도 서버는 기동된다."""
    try:
        from scoring.db.connection import get_engine, get_session_factory
        from scoring.db.models import Base
        engine = get_engine()
        # 테이블이 없으면 생성 (개발/테스트용, 프로덕션은 Alembic 사용)
        Base.metadata.create_all(bind=engine)

        # 피처 정의 자동 등록
        SessionLocal = get_session_factory(engine)
        db = SessionLocal()
        try:
            from scoring.repositories.feature_store import register_default_features
            register_default_features(db)
        finally:
            db.close()

        logger.info("DB 초기화 완료")
    except Exception as e:
        logger.warning("DB 초기화 실패 (서버는 계속 운영): %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작 시 모델과 메타데이터를 1회 로드한다."""
    global _model, _metadata, _model_version
    try:
        _model = load_model(str(_config.MODEL_PATH))
        _metadata = load_metadata(str(_config.METADATA_PATH))
        _model_version = _metadata.get("version", "unknown")
        logger.info("서버 시작: 모델 로드 완료 (version=%s)", _model_version)
    except FileNotFoundError as e:
        logger.error("모델 로드 실패: %s", e)
        raise

    _try_init_db()

    yield
    logger.info("서버 종료")


app = FastAPI(
    title="개인 신용 부도 예측 API (CSS 모델)",
    description="LightGBM + SHAP 기반 부도 확률 예측 및 설명",
    version="2.0.0",
    lifespan=lifespan,
)


# ── 요청/응답 스키마 ───────────────────────────────────────
class PredictRequest(BaseModel):
    """예측 요청 스키마."""
    customer_id: str


class PredictResponse(BaseModel):
    probability_of_default: float
    risk_grade: str
    feature_contributions: Dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    trained_at: Optional[str] = None
    validation_auc: Optional[float] = None
    algorithm: Optional[str] = None


class ErrorResponse(BaseModel):
    error: str
    detail: str


class ModelSummary(BaseModel):
    version: str
    status: str
    is_active: bool
    algorithm: str
    metrics: Optional[dict] = None
    data_count: Optional[int] = None
    trained_at: Optional[str] = None
    activated_at: Optional[str] = None


class PredictionHistoryItem(BaseModel):
    request_id: str
    customer_id: Optional[str] = None
    accessed_by: str
    action_type: str
    model_version: str
    probability_of_default: float
    risk_grade: str
    response_time_ms: int
    created_at: str


# ── 고객 관련 스키마 ──────────────────────────────────────
class CustomerCreateRequest(BaseModel):
    customer_id: str
    age: Optional[int] = None
    income: Optional[float] = None
    employment_years: Optional[int] = None
    loan_amount: Optional[float] = None
    loan_term: Optional[int] = None
    credit_history_length: Optional[int] = None
    late_payment_count: Optional[int] = None


class CustomerUpdateRequest(BaseModel):
    age: Optional[int] = None
    income: Optional[float] = None
    employment_years: Optional[int] = None
    loan_amount: Optional[float] = None
    loan_term: Optional[int] = None
    credit_history_length: Optional[int] = None
    late_payment_count: Optional[int] = None
    is_active: Optional[bool] = None


class CustomerResponse(BaseModel):
    customer_id: str
    age: Optional[int] = None
    income: Optional[float] = None
    employment_years: Optional[int] = None
    loan_amount: Optional[float] = None
    loan_term: Optional[int] = None
    credit_history_length: Optional[int] = None
    late_payment_count: Optional[int] = None
    is_active: bool
    created_at: str
    updated_at: str


# ── 동의 관련 스키마 ──────────────────────────────────────
class ConsentCreateRequest(BaseModel):
    consent_type: str
    consented: bool
    consented_at: str  # ISO 8601
    expires_at: Optional[str] = None
    channel: str
    consent_version: Optional[str] = None
    ip_address: Optional[str] = None
    registered_by: Optional[str] = None
    evidence_ref: Optional[str] = None
    note: Optional[str] = None

    @field_validator("consent_type")
    @classmethod
    def validate_consent_type(cls, v: str) -> str:
        if v not in ALLOWED_CONSENT_TYPES:
            raise ValueError(f"consent_type must be one of {ALLOWED_CONSENT_TYPES}")
        return v

    @field_validator("channel")
    @classmethod
    def validate_channel(cls, v: str) -> str:
        if v not in ALLOWED_CONSENT_CHANNELS:
            raise ValueError(f"channel must be one of {ALLOWED_CONSENT_CHANNELS}")
        return v


class ConsentResponse(BaseModel):
    id: int
    customer_id: str
    consent_type: str
    consented: bool
    consented_at: str
    expires_at: Optional[str] = None
    channel: str
    consent_version: Optional[str] = None
    registered_by: Optional[str] = None
    evidence_ref: Optional[str] = None
    created_at: str


class ConsentHistoryResponse(BaseModel):
    customer_id: str
    consents: List[ConsentResponse]
    total: int


class AuditConsentResponse(BaseModel):
    items: List[ConsentResponse]
    total: int
    limit: int
    offset: int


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


def _get_db_session():
    """DB 세션을 가져온다. DB 미연결 시 None."""
    try:
        from scoring.db.connection import get_session_factory
        return get_session_factory()()
    except Exception:
        return None


def _save_prediction_log(
    db,
    customer_id: str,
    accessed_by: str,
    input_data: dict,
    result: dict,
    response_time_ms: int,
    client_ip: str,
):
    """예측 이력을 best-effort로 저장한다."""
    if db is None:
        return
    try:
        from scoring.repositories.prediction_log import create_prediction_log
        create_prediction_log(
            db=db,
            customer_id=customer_id,
            accessed_by=accessed_by,
            action_type="predict",
            model_version=_model_version or "unknown",
            input_data=input_data,
            probability_of_default=result["probability_of_default"],
            risk_grade=result["risk_grade"],
            feature_contributions=result["feature_contributions"],
            response_time_ms=response_time_ms,
            client_ip=client_ip,
        )
        db.commit()
    except Exception as e:
        logger.warning("예측 이력 저장 실패 (best-effort): %s", e)
        try:
            db.rollback()
        except Exception:
            pass


# ── 엔드포인트 ─────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse, responses={422: {"model": ErrorResponse}})
async def predict_endpoint(
    request_body: PredictRequest,
    request: Request,
    api_key: str = Depends(verify_api_key),
):
    """
    customer_id로 DB에서 피처를 조회하여 부도 확률, risk_grade, SHAP 기반 피처 기여도를 반환한다.
    API Key 인증 필수. 동의 검증 포함.
    """
    start_time = time.time()

    customer_id = request_body.customer_id

    # Step 0: DB 연결 확인 (MUST-1)
    db = _get_db_session()
    if db is None:
        raise ServiceUnavailableError("동의 검증 서비스를 사용할 수 없습니다")

    try:
        # Step 1: 고객 존재 확인
        from scoring.repositories.customer import get_customer_by_id
        customer = get_customer_by_id(db, customer_id)
        if customer is None:
            raise CustomerNotFoundError(customer_id)

        # Step 2: 고객 활성 상태 확인
        if not customer.is_active:
            raise CustomerInactiveError(customer_id)

        # Step 3: 피처 데이터 최신 여부 확인 (30일 이내)
        from datetime import timedelta
        if customer.updated_at:
            now = datetime.now(timezone.utc)
            updated_at = customer.updated_at
            # timezone-naive인 경우 UTC로 간주
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
            age_days = (now - updated_at).days
            if age_days > CUSTOMER_DATA_FRESHNESS_DAYS:
                raise StaleDataError(customer_id)

        # Step 4: 동의 검증
        from scoring.repositories.consent_log import check_consent_valid
        for consent_type in REQUIRED_CONSENT_TYPES_FOR_PREDICT:
            if not check_consent_valid(db, customer_id, consent_type):
                raise ConsentRequiredError(customer_id, consent_type)

        # Step 5: customers 테이블에서 피처 추출
        feature_fields = FEATURE_COLUMNS
        input_dict = {}
        missing_fields = []
        for field in feature_fields:
            value = getattr(customer, field, None)
            if value is None:
                missing_fields.append(field)
            else:
                input_dict[field] = value
        if missing_fields:
            raise IncompleteDataError(missing_fields)

    except BusinessError:
        db.close()
        raise

    # Step 6: 예측 수행
    try:
        result = predict(_model, input_dict)
    except Exception as e:
        logger.error("예측 오류: %s", e, exc_info=True)
        db.close()
        raise HTTPException(
            status_code=500,
            detail={"error": "prediction_error", "detail": str(e)},
        )

    elapsed_ms = int((time.time() - start_time) * 1000)

    # Step 7: 이력 저장 (best-effort)
    client_ip = request.client.host if request.client else None
    masked_key = api_key[:4] + "****" if api_key and len(api_key) >= 4 else "****"
    try:
        _save_prediction_log(
            db=db,
            customer_id=customer_id,
            accessed_by=masked_key,
            input_data=input_dict,
            result=result,
            response_time_ms=elapsed_ms,
            client_ip=client_ip,
        )
    finally:
        db.close()

    return PredictResponse(**result)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """서버 상태 확인. 모델 로드 여부 및 메타정보를 반환한다. 인증 불필요."""
    if _model is None:
        return HealthResponse(status="unhealthy", model_loaded=False)

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_version=_model_version,
        trained_at=_metadata.get("trained_at") if _metadata else None,
        validation_auc=_metadata.get("metrics", {}).get("validation_auc") if _metadata else None,
        algorithm=_metadata.get("algorithm") if _metadata else None,
    )


@app.get("/models", response_model=List[ModelSummary])
async def list_models(api_key: str = Depends(verify_api_key)):
    """등록된 모델 버전 목록을 조회한다."""
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.services.model_version_service import get_model_list
        models = get_model_list(db)
        return models
    finally:
        db.close()


@app.get("/models/{version}")
async def get_model_detail(version: str, api_key: str = Depends(verify_api_key)):
    """특정 버전의 상세 정보를 조회한다."""
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.services.model_version_service import get_model_detail as get_detail
        detail = get_detail(db, version)
        if not detail:
            raise HTTPException(status_code=404, detail=f"모델 버전 '{version}'을 찾을 수 없습니다")
        return detail
    finally:
        db.close()


@app.post("/models/{version}/activate")
async def activate_model(version: str, api_key: str = Depends(verify_api_key)):
    """특정 버전의 모델을 서빙 모델로 전환(롤백)한다."""
    global _model, _metadata, _model_version

    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.services.model_version_service import activate_model_version
        success, message = activate_model_version(db, version)
        if not success:
            raise HTTPException(status_code=400, detail=message)

        # 모델 재로드
        _model = load_model(str(_config.MODEL_PATH))
        _metadata = load_metadata(str(_config.METADATA_PATH))
        _model_version = version

        return {"message": message, "version": version}
    finally:
        db.close()


@app.get("/predictions/history", response_model=List[PredictionHistoryItem])
async def get_prediction_history(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    customer_id: Optional[str] = None,
    accessed_by: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    api_key: str = Depends(verify_api_key),
):
    """
    예측 이력을 조회한다 (감사용).

    금감원/ISMS-P 감사 시 특정 기간/고객의 전체 조회 이력 추출 가능.
    """
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.repositories.prediction_log import get_prediction_history as get_history

        start_dt = datetime.fromisoformat(start_date) if start_date else None
        end_dt = datetime.fromisoformat(end_date) if end_date else None

        logs = get_history(
            db=db,
            start_date=start_dt,
            end_date=end_dt,
            customer_id=customer_id,
            accessed_by=accessed_by,
            limit=limit,
            offset=offset,
        )

        return [
            PredictionHistoryItem(
                request_id=log.request_id,
                customer_id=log.customer_id,
                accessed_by=log.accessed_by,
                action_type=log.action_type,
                model_version=log.model_version,
                probability_of_default=log.probability_of_default,
                risk_grade=log.risk_grade,
                response_time_ms=log.response_time_ms,
                created_at=log.created_at.isoformat() if log.created_at else "",
            )
            for log in logs
        ]
    finally:
        db.close()


# ── 고객 관리 엔드포인트 ─────────────────────────────────


def _customer_to_response(customer) -> CustomerResponse:
    """Customer ORM 객체를 응답 스키마로 변환한다."""
    return CustomerResponse(
        customer_id=customer.customer_id,
        age=customer.age,
        income=customer.income,
        employment_years=customer.employment_years,
        loan_amount=customer.loan_amount,
        loan_term=customer.loan_term,
        credit_history_length=customer.credit_history_length,
        late_payment_count=customer.late_payment_count,
        is_active=customer.is_active,
        created_at=customer.created_at.isoformat() if customer.created_at else "",
        updated_at=customer.updated_at.isoformat() if customer.updated_at else "",
    )


@app.post("/customers", response_model=CustomerResponse, status_code=201)
async def create_customer_endpoint(
    request_body: CustomerCreateRequest,
    api_key: str = Depends(verify_api_key),
):
    """고객 마스터 데이터를 등록한다. API Key 인증 필수."""
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.repositories.customer import create_customer
        customer = create_customer(
            db=db,
            customer_id=request_body.customer_id,
            age=request_body.age,
            income=request_body.income,
            employment_years=request_body.employment_years,
            loan_amount=request_body.loan_amount,
            loan_term=request_body.loan_term,
            credit_history_length=request_body.credit_history_length,
            late_payment_count=request_body.late_payment_count,
        )
        db.commit()
        return _customer_to_response(customer)
    except Exception as e:
        db.rollback()
        error_msg = str(e)
        if "UNIQUE" in error_msg.upper() or "unique" in error_msg or "IntegrityError" in type(e).__name__:
            raise HTTPException(
                status_code=409,
                detail=f"고객 ID '{request_body.customer_id}'이 이미 존재합니다",
            )
        raise
    finally:
        db.close()


@app.get("/customers/{customer_id}", response_model=CustomerResponse)
async def get_customer_endpoint(
    customer_id: str,
    api_key: str = Depends(verify_api_key),
):
    """고객 정보를 조회한다. API Key 인증 필수."""
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.repositories.customer import get_customer_by_id
        customer = get_customer_by_id(db, customer_id)
        if customer is None:
            raise CustomerNotFoundError(customer_id)
        return _customer_to_response(customer)
    finally:
        db.close()


@app.put("/customers/{customer_id}", response_model=CustomerResponse)
async def update_customer_endpoint(
    customer_id: str,
    request_body: CustomerUpdateRequest,
    api_key: str = Depends(verify_api_key),
):
    """고객 정보를 수정한다. API Key 인증 필수."""
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.repositories.customer import update_customer
        updates = {k: v for k, v in request_body.model_dump().items() if v is not None}
        if not updates:
            raise HTTPException(status_code=422, detail="수정할 필드가 없습니다")
        customer = update_customer(db, customer_id, updates)
        if customer is None:
            raise CustomerNotFoundError(customer_id)
        db.commit()
        return _customer_to_response(customer)
    except (BusinessError, HTTPException):
        raise
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ── 동의 관리 엔드포인트 ─────────────────────────────────


def _consent_to_response(log, customer_id: str = None) -> ConsentResponse:
    """ConsentLog ORM 객체를 응답 스키마로 변환한다."""
    return ConsentResponse(
        id=log.id,
        customer_id=log.customer_id,
        consent_type=log.consent_type,
        consented=log.consented,
        consented_at=log.consented_at.isoformat() if log.consented_at else "",
        expires_at=log.expires_at.isoformat() if log.expires_at else None,
        channel=log.channel,
        consent_version=log.consent_version,
        registered_by=log.registered_by,
        evidence_ref=log.evidence_ref,
        created_at=log.created_at.isoformat() if log.created_at else "",
    )


@app.post("/customers/{customer_id}/consent", response_model=ConsentResponse, status_code=201)
async def create_consent_endpoint(
    customer_id: str,
    request_body: ConsentCreateRequest,
    api_key: str = Depends(verify_api_key),
):
    """동의 이력을 등록한다. 고객이 사전 등록되어 있어야 한다."""
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        # 고객 존재 확인 (순서 강제)
        from scoring.repositories.customer import get_customer_by_id
        customer = get_customer_by_id(db, customer_id)
        if customer is None:
            raise CustomerNotFoundError(customer_id)

        from scoring.repositories.consent_log import create_consent_log

        consented_at = datetime.fromisoformat(request_body.consented_at)
        expires_at = (
            datetime.fromisoformat(request_body.expires_at)
            if request_body.expires_at
            else None
        )

        log = create_consent_log(
            db=db,
            customer_id=customer_id,
            consent_type=request_body.consent_type,
            consented=request_body.consented,
            consented_at=consented_at,
            expires_at=expires_at,
            channel=request_body.channel,
            consent_version=request_body.consent_version,
            ip_address=request_body.ip_address,
            registered_by=request_body.registered_by,
            evidence_ref=request_body.evidence_ref,
            note=request_body.note,
        )
        db.commit()
        return _consent_to_response(log, customer_id)
    except BusinessError:
        raise
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@app.get("/customers/{customer_id}/consent", response_model=ConsentHistoryResponse)
async def get_customer_consent_history(
    customer_id: str,
    consent_type: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    api_key: str = Depends(verify_api_key),
):
    """고객의 동의 이력을 조회한다. API Key 인증 필수."""
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.repositories.consent_log import count_consents, get_consent_history

        logs = get_consent_history(
            db=db,
            customer_id=customer_id,
            consent_type=consent_type,
            limit=limit,
            offset=offset,
        )
        total = count_consents(
            db=db,
            customer_id=customer_id,
            consent_type=consent_type,
        )

        return ConsentHistoryResponse(
            customer_id=customer_id,
            consents=[_consent_to_response(log) for log in logs],
            total=total,
        )
    finally:
        db.close()


@app.get("/audit/consents", response_model=AuditConsentResponse)
async def get_audit_consents(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    customer_id: Optional[str] = None,
    consent_type: Optional[str] = None,
    channel: Optional[str] = None,
    limit: int = 1000,
    offset: int = 0,
    api_key: str = Depends(verify_api_key),
):
    """
    감사용 동의 이력을 추출한다.

    금감원/ISMS-P 감사 시 전체 동의 이력을 기간별/고객별로 추출한다.
    """
    db = _get_db_session()
    if not db:
        raise HTTPException(status_code=503, detail="DB 연결 불가")
    try:
        from scoring.repositories.consent_log import count_consents, get_consent_history

        start_dt = datetime.fromisoformat(start_date) if start_date else None
        end_dt = datetime.fromisoformat(end_date) if end_date else None

        logs = get_consent_history(
            db=db,
            customer_id=customer_id,
            consent_type=consent_type,
            channel=channel,
            start_date=start_dt,
            end_date=end_dt,
            limit=limit,
            offset=offset,
        )
        total = count_consents(
            db=db,
            customer_id=customer_id,
            consent_type=consent_type,
            channel=channel,
            start_date=start_dt,
            end_date=end_dt,
        )

        return AuditConsentResponse(
            items=[_consent_to_response(log) for log in logs],
            total=total,
            limit=limit,
            offset=offset,
        )
    finally:
        db.close()
