"""
Pydantic 요청/응답 모델 정의

API 엔드포인트에서 사용하는 모든 스키마를 중앙 집중 관리한다.
입력 데이터 검증(VALIDATION_RULES 기반)을 포함한다.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, field_validator, model_validator

from scoring.config import (
    ALLOWED_CONSENT_CHANNELS,
    ALLOWED_CONSENT_TYPES,
    VALIDATION_RULES,
)
from scoring.validators import validate_field


# ── Reason Code 관련 스키마 ───────────────────────────────
class ReasonCode(BaseModel):
    """자동화평가 설명의무 대응을 위한 Reason Code."""
    feature: str
    direction: str  # "increase" or "decrease"
    description: str
    contribution: float


# ── 예측 관련 스키마 ──────────────────────────────────────
class PredictRequest(BaseModel):
    """예측 요청 스키마."""
    customer_id: str
    include_explanations: bool = True


class PredictResponse(BaseModel):
    """예측 응답 스키마."""
    probability_of_default: float
    risk_grade: str
    feature_contributions: Dict[str, float]
    reason_codes: List[ReasonCode] = []
    credit_info_weights: Dict[str, float] = {}
    used_credit_info: List[str] = []


class HealthResponse(BaseModel):
    """헬스체크 응답."""
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    trained_at: Optional[str] = None
    validation_auc: Optional[float] = None
    algorithm: Optional[str] = None


class ErrorResponse(BaseModel):
    """에러 응답."""
    error: str
    detail: str


# ── 모델 관련 스키마 ──────────────────────────────────────
class ModelSummary(BaseModel):
    """모델 버전 요약."""
    version: str
    status: str
    is_active: bool
    algorithm: str
    metrics: Optional[dict] = None
    data_count: Optional[int] = None
    trained_at: Optional[str] = None
    activated_at: Optional[str] = None


class PredictionHistoryItem(BaseModel):
    """예측 이력 항목."""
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
def _validate_customer_field(field_name: str, value: Any) -> Any:
    """고객 필드를 VALIDATION_RULES 기반으로 검증한다."""
    if value is None:
        return value
    valid, message = validate_field(field_name, value)
    if not valid:
        raise ValueError(message)
    return value


class CustomerCreateRequest(BaseModel):
    """고객 등록 요청."""
    customer_id: str
    age: Optional[int] = None
    income: Optional[float] = None
    employment_years: Optional[int] = None
    loan_amount: Optional[float] = None
    loan_term: Optional[int] = None
    credit_history_length: Optional[int] = None
    late_payment_count: Optional[int] = None

    @field_validator("age")
    @classmethod
    def validate_age(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("age", v)

    @field_validator("income")
    @classmethod
    def validate_income(cls, v: Optional[float]) -> Optional[float]:
        return _validate_customer_field("income", v)

    @field_validator("employment_years")
    @classmethod
    def validate_employment_years(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("employment_years", v)

    @field_validator("loan_amount")
    @classmethod
    def validate_loan_amount(cls, v: Optional[float]) -> Optional[float]:
        return _validate_customer_field("loan_amount", v)

    @field_validator("loan_term")
    @classmethod
    def validate_loan_term(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("loan_term", v)

    @field_validator("credit_history_length")
    @classmethod
    def validate_credit_history_length(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("credit_history_length", v)

    @field_validator("late_payment_count")
    @classmethod
    def validate_late_payment_count(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("late_payment_count", v)


class CustomerUpdateRequest(BaseModel):
    """고객 정보 수정 요청."""
    age: Optional[int] = None
    income: Optional[float] = None
    employment_years: Optional[int] = None
    loan_amount: Optional[float] = None
    loan_term: Optional[int] = None
    credit_history_length: Optional[int] = None
    late_payment_count: Optional[int] = None
    is_active: Optional[bool] = None

    @field_validator("age")
    @classmethod
    def validate_age(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("age", v)

    @field_validator("income")
    @classmethod
    def validate_income(cls, v: Optional[float]) -> Optional[float]:
        return _validate_customer_field("income", v)

    @field_validator("employment_years")
    @classmethod
    def validate_employment_years(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("employment_years", v)

    @field_validator("loan_amount")
    @classmethod
    def validate_loan_amount(cls, v: Optional[float]) -> Optional[float]:
        return _validate_customer_field("loan_amount", v)

    @field_validator("loan_term")
    @classmethod
    def validate_loan_term(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("loan_term", v)

    @field_validator("credit_history_length")
    @classmethod
    def validate_credit_history_length(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("credit_history_length", v)

    @field_validator("late_payment_count")
    @classmethod
    def validate_late_payment_count(cls, v: Optional[int]) -> Optional[int]:
        return _validate_customer_field("late_payment_count", v)


class CustomerResponse(BaseModel):
    """고객 정보 응답."""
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
    """동의 등록 요청."""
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
    """동의 이력 응답."""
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
    """고객 동의 이력 응답."""
    customer_id: str
    consents: List[ConsentResponse]
    total: int


class AuditConsentResponse(BaseModel):
    """감사용 동의 이력 응답."""
    items: List[ConsentResponse]
    total: int
    limit: int
    offset: int


# ── 배치 예측 스키마 ─────────────────────────────────────
class BatchPredictRequest(BaseModel):
    """배치 예측 요청."""
    customer_ids: List[str]
    include_explanations: bool = True

    @field_validator("customer_ids")
    @classmethod
    def validate_customer_ids(cls, v: List[str]) -> List[str]:
        if len(v) == 0:
            raise ValueError("customer_ids must not be empty")
        if len(v) > 100:
            raise ValueError("customer_ids must not exceed 100 items")
        return v


class BatchPredictItem(BaseModel):
    """배치 예측 개별 결과."""
    customer_id: str
    success: bool
    probability_of_default: Optional[float] = None
    risk_grade: Optional[str] = None
    feature_contributions: Optional[Dict[str, float]] = None
    reason_codes: Optional[List[ReasonCode]] = None
    credit_info_weights: Optional[Dict[str, float]] = None
    used_credit_info: Optional[List[str]] = None
    error: Optional[str] = None


class BatchPredictResponse(BaseModel):
    """배치 예측 응답."""
    results: List[BatchPredictItem]
    total: int
    success_count: int
    failure_count: int
