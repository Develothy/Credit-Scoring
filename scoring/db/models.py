"""
ORM 모델 정의

전체 테이블의 SQLAlchemy ORM 모델을 정의한다.
- feature_definitions: 피처 정의
- feature_values: 피처 통계 요약
- model_registry: 모델 메타데이터/버전 관리
- prediction_logs: 예측 조회 이력 (append-only)
- data_snapshots: 학습 데이터 스냅샷
- feature_change_logs: 피처 변경 이력
- customers: 고객 마스터
- consent_logs: 개인정보 동의 이력 (append-only)
"""

from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """SQLAlchemy 기본 클래스."""
    pass


# SQLite 호환을 위해 JSONB 대신 JSON 타입 팔백
try:
    from sqlalchemy import JSON as JSONType
except ImportError:
    JSONType = Text

# PostgreSQL JSONB를 기본으로 사용하되 SQLite에서는 JSON으로 폴백
from sqlalchemy import JSON

_JSON = JSON().with_variant(JSONB, "postgresql")

# consent_logs.id는 append-only 대량 이력 테이블이므로 PostgreSQL에서는 BigInteger(BIGSERIAL)를 사용하되,
# SQLite 테스트 환경에서는 Integer로 폴백한다 (SQLite는 INTEGER PRIMARY KEY만 AUTOINCREMENT 지원).
_BigIntPK = BigInteger().with_variant(Integer, "sqlite")


class FeatureDefinition(Base):
    """피처 정의 테이블."""
    __tablename__ = "feature_definitions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    feature_name = Column(String(100), unique=True, nullable=False)
    feature_type = Column(String(20), nullable=False)  # 'raw' or 'derived'
    data_type = Column(String(20), nullable=False)
    description = Column(Text, nullable=True)
    derivation_logic = Column(Text, nullable=True)
    fss_category = Column(String(50), nullable=True)
    validation_rule = Column(_JSON, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("idx_feature_definitions_name", "feature_name"),
        Index("idx_feature_definitions_type", "feature_type"),
    )


class DataSnapshot(Base):
    """학습 데이터 스냅샷 테이블."""
    __tablename__ = "data_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    snapshot_name = Column(String(100), unique=True, nullable=False)
    data_source = Column(String(200), nullable=False)
    row_count = Column(Integer, nullable=False)
    feature_list = Column(_JSON, nullable=False)
    default_rate = Column(Float, nullable=False)
    feature_statistics = Column(_JSON, nullable=True)
    class_distribution = Column(_JSON, nullable=True)
    preprocessing_config = Column(_JSON, nullable=True)
    data_hash = Column(String(64), nullable=False)
    storage_path = Column(String(500), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    # Relationships
    feature_values = relationship("FeatureValue", back_populates="snapshot", cascade="all, delete-orphan")
    models = relationship("ModelRegistry", back_populates="snapshot")

    __table_args__ = (
        Index("idx_data_snapshots_name", "snapshot_name"),
        Index("idx_data_snapshots_created_at", "created_at"),
    )


class FeatureValue(Base):
    """피처 통계 요약 테이블."""
    __tablename__ = "feature_values"

    id = Column(Integer, primary_key=True, autoincrement=True)
    snapshot_id = Column(Integer, ForeignKey("data_snapshots.id"), nullable=False)
    feature_name = Column(String(100), nullable=False)
    min_value = Column(Float, nullable=True)
    max_value = Column(Float, nullable=True)
    mean_value = Column(Float, nullable=True)
    median_value = Column(Float, nullable=True)
    std_value = Column(Float, nullable=True)
    null_count = Column(Integer, nullable=True)
    null_rate = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    # Relationships
    snapshot = relationship("DataSnapshot", back_populates="feature_values")

    __table_args__ = (
        Index("idx_feature_values_snapshot", "snapshot_id"),
        Index("idx_feature_values_snapshot_feature", "snapshot_id", "feature_name"),
    )


class ModelRegistry(Base):
    """모델 메타데이터/버전 관리 테이블."""
    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version = Column(String(20), unique=True, nullable=False)
    algorithm = Column(String(50), nullable=False)
    hyperparameters = Column(_JSON, nullable=False)
    features = Column(_JSON, nullable=False)
    metrics = Column(_JSON, nullable=False)
    feature_importance = Column(_JSON, nullable=True)
    model_file_path = Column(String(500), nullable=False)
    clip_bounds = Column(_JSON, nullable=True)
    snapshot_id = Column(Integer, ForeignKey("data_snapshots.id"), nullable=True)
    data_count = Column(Integer, nullable=False)
    is_active = Column(Boolean, nullable=False, default=False)
    status = Column(String(20), nullable=False, default="trained")
    trained_at = Column(DateTime(timezone=True), nullable=False)
    activated_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    # Relationships
    snapshot = relationship("DataSnapshot", back_populates="models")

    __table_args__ = (
        Index("idx_model_registry_version", "version"),
        Index(
            "idx_model_registry_single_active",
            "is_active",
            unique=True,
            postgresql_where=(Column("is_active") == True),
            sqlite_where=(Column("is_active") == True),
        ),
    )


class PredictionLog(Base):
    """예측 조회 이력 테이블 (append-only)."""
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(36), nullable=False)
    customer_id = Column(String(50), nullable=True)
    accessed_by = Column(String(100), nullable=False)
    action_type = Column(String(20), nullable=False, default="predict")
    model_version = Column(String(20), nullable=False)
    input_data = Column(_JSON, nullable=False)
    probability_of_default = Column(Float, nullable=False)
    risk_grade = Column(String(20), nullable=False)
    feature_contributions = Column(_JSON, nullable=False)
    response_time_ms = Column(Integer, nullable=False)
    client_ip = Column(String(45), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("idx_prediction_logs_created_at", "created_at"),
        Index("idx_prediction_logs_request_id", "request_id"),
        Index("idx_prediction_logs_model_version", "model_version"),
        Index("idx_prediction_logs_customer_id", "customer_id"),
        Index("idx_prediction_logs_accessed_by", "accessed_by"),
    )


class FeatureChangeLog(Base):
    """피처 변경 이력 테이블."""
    __tablename__ = "feature_change_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    feature_name = Column(String(100), nullable=False)
    change_type = Column(String(20), nullable=False)  # 'created', 'updated', 'deactivated'
    old_value = Column(_JSON, nullable=True)
    new_value = Column(_JSON, nullable=True)
    changed_by = Column(String(100), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("idx_feature_change_logs_feature", "feature_name"),
        Index("idx_feature_change_logs_created_at", "created_at"),
    )


class Customer(Base):
    """고객 마스터 테이블 (현재 상태만 보유)."""
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(50), unique=True, nullable=False)
    age = Column(Integer, nullable=True)
    income = Column(Float, nullable=True)
    employment_years = Column(Integer, nullable=True)
    loan_amount = Column(Float, nullable=True)
    loan_term = Column(Integer, nullable=True)
    credit_history_length = Column(Integer, nullable=True)
    late_payment_count = Column(Integer, nullable=True)
    extra_data = Column(_JSON, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False,
                        default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False,
                        default=lambda: datetime.now(timezone.utc),
                        onupdate=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("idx_customers_customer_id", "customer_id"),
        Index("idx_customers_created_at", "created_at"),
    )


class CustomerHistory(Base):
    """고객 변경 이력 테이블 (append-only)."""
    __tablename__ = "customer_histories"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(50), nullable=False)
    age = Column(Integer, nullable=True)
    income = Column(Float, nullable=True)
    employment_years = Column(Integer, nullable=True)
    loan_amount = Column(Float, nullable=True)
    loan_term = Column(Integer, nullable=True)
    credit_history_length = Column(Integer, nullable=True)
    late_payment_count = Column(Integer, nullable=True)
    is_active = Column(Boolean, nullable=False)
    changed_by = Column(String(100), nullable=True)
    change_reason = Column(String(200), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False,
                        default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("idx_customer_histories_customer_id", "customer_id"),
        Index("idx_customer_histories_created_at", "created_at"),
    )


class OutcomeLog(Base):
    """백테스팅 실적 기록 테이블.

    1 prediction -> 최대 3 outcome rows (3m, 6m, 12m).
    관측 기간 추가 시 DDL 변경 불필요 (행 기반 설계).
    """
    __tablename__ = "outcome_logs"

    id = Column(_BigIntPK, primary_key=True, autoincrement=True)
    prediction_log_id = Column(BigInteger, ForeignKey("prediction_logs.id"), nullable=True)
    customer_id = Column(String(50), nullable=False)
    model_version = Column(String(50), nullable=False)
    predicted_pd = Column(Float, nullable=False)
    predicted_grade = Column(String(20), nullable=False)
    actual_default = Column(Boolean, nullable=False)
    prediction_date = Column(DateTime(timezone=True), nullable=False)
    observation_date = Column(DateTime(timezone=True), nullable=False)
    observation_period = Column(String(10), nullable=False)  # '3m', '6m', '12m'
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    __table_args__ = (
        UniqueConstraint(
            "prediction_log_id", "observation_period",
            name="uq_outcome_prediction_period",
        ),
        Index("idx_outcome_logs_customer_id", "customer_id"),
        Index("idx_outcome_logs_model_version", "model_version"),
        Index("idx_outcome_logs_observation_period", "observation_period"),
        Index("idx_outcome_logs_created_at", "created_at"),
    )


class ConsentLog(Base):
    """개인정보 동의 이력 테이블 (append-only)."""
    __tablename__ = "consent_logs"

    id = Column(_BigIntPK, primary_key=True, autoincrement=True)
    customer_id = Column(String(50), nullable=False)
    consent_type = Column(String(50), nullable=False)
    consented = Column(Boolean, nullable=False)
    consented_at = Column(DateTime(timezone=True), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=True)
    channel = Column(String(30), nullable=False)
    consent_version = Column(String(20), nullable=True)
    ip_address = Column(String(45), nullable=True)
    registered_by = Column(String(100), nullable=True)
    evidence_ref = Column(String(500), nullable=True)
    note = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False,
                        default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("idx_consent_logs_customer_id", "customer_id"),
        Index("idx_consent_logs_customer_type", "customer_id", "consent_type"),
        Index("idx_consent_logs_consented_at", "consented_at"),
        Index("idx_consent_logs_created_at", "created_at"),
    )
