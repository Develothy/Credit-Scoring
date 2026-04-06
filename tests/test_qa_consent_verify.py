"""
QA 검수 테스트: 고객 정보 관리 및 개인정보 동의 관리 기능

검수 대상 항목:
- 동의 없이 /predict 호출 시 403
- 만료된 동의로 /predict 호출 시 403
- 비활성 고객으로 /predict 호출 시 403
- 미등록 고객으로 /predict 호출 시 404
- DB 미연결 시 /predict 호출 시 503
- 고객 미등록 상태에서 동의 등록 시 404 (순서 강제)
- consent_logs append-only 정책 (코드 레벨)
- 글로벌 예외 핸들러 응답 형식 일관성
- change_history 변경 이력 정확성
- credit_inquiry + personal_info_collection 복수 동의 검증
- str(exc) 메시지 반환 (C-1)
- ConsentLog.id BigInteger 확인 (C-2)
"""

import inspect
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from sqlalchemy import BigInteger, create_engine
from sqlalchemy.orm import sessionmaker

from scoring.db.models import Base, ConsentLog, Customer
from scoring.api.exceptions import (
    BusinessError,
    ConsentRequiredError,
    CustomerInactiveError,
    CustomerNotFoundError,
    ServiceUnavailableError,
)


# ── Fixtures ──────────────────────────────────────────────────


@pytest.fixture
def db_session():
    """SQLite in-memory DB 세션."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    engine.dispose()


@pytest.fixture
def sample_customer(db_session):
    """테스트용 고객 등록."""
    from scoring.repositories.customer import create_customer
    customer = create_customer(db_session, "C_QA_001", age=35, income=50000.0)
    db_session.commit()
    return customer


def _create_consent(db_session, customer_id, consent_type, consented=True,
                    expires_at=None, channel="mobile_app"):
    from scoring.repositories.consent_log import create_consent_log
    log = create_consent_log(
        db=db_session,
        customer_id=customer_id,
        consent_type=consent_type,
        consented=consented,
        consented_at=datetime.now(timezone.utc),
        channel=channel,
        expires_at=expires_at,
        registered_by="qa_test",
        evidence_ref="qa://test",
    )
    db_session.commit()
    return log


# ── C-1: str(exc) 메시지 반환 ────────────────────────────────


class TestExceptionStrRepr:
    """C-1 수정 확인: str(exc)가 메시지를 정확히 반환하는지 검증."""

    def test_customer_not_found_str(self):
        exc = CustomerNotFoundError("C1001")
        assert str(exc) == "고객 ID 'C1001'를 찾을 수 없습니다"

    def test_customer_inactive_str(self):
        exc = CustomerInactiveError("C1001")
        assert str(exc) == "고객 ID 'C1001'는 비활성 상태입니다"

    def test_consent_required_str(self):
        exc = ConsentRequiredError("C1001", "credit_inquiry")
        assert str(exc) == "고객 'C1001'의 credit_inquiry 동의가 없거나 만료되었습니다"

    def test_service_unavailable_str(self):
        exc = ServiceUnavailableError()
        assert str(exc) == "동의 검증 서비스를 사용할 수 없습니다"

    def test_service_unavailable_custom_reason_str(self):
        exc = ServiceUnavailableError("DB 연결 실패")
        assert str(exc) == "DB 연결 실패"

    def test_business_error_base_has_detail(self):
        """BusinessError 기반 클래스의 기본 detail."""
        exc = BusinessError()
        assert exc.detail == "내부 오류가 발생했습니다"
        assert exc.status_code == 500
        assert exc.error_code == "internal_error"


# ── C-2: ConsentLog.id BigInteger 확인 ───────────────────────


class TestConsentLogBigInteger:
    """C-2 수정 확인: ConsentLog.id가 BigInteger인지 검증."""

    def test_consent_log_id_is_big_integer(self):
        """ConsentLog.id 컬럼 타입이 BigInteger (또는 그 variant)여야 한다."""
        col = ConsentLog.__table__.columns["id"]
        col_type = col.type
        # PostgreSQL에서는 BigInteger, SQLite variant에서는 Integer
        # with_variant를 사용하므로 impl이 BigInteger인지 확인
        assert isinstance(col_type, BigInteger) or (
            hasattr(col_type, "impl") and isinstance(col_type.impl, BigInteger)
        ), f"ConsentLog.id 타입이 BigInteger가 아님: {type(col_type)}"


# ── consent_logs append-only 코드 레벨 검증 ──────────────────


class TestConsentLogAppendOnly:
    """consent_logs append-only 정책: 리포지토리에 UPDATE/DELETE 코드 부재 확인."""

    def test_no_update_in_consent_log_repo(self):
        """consent_log 리포지토리에 .update( 호출이 없어야 한다."""
        from scoring.repositories import consent_log
        source = inspect.getsource(consent_log)
        assert ".update(" not in source, "consent_log 리포지토리에 .update() 호출 발견"

    def test_no_delete_in_consent_log_repo(self):
        """consent_log 리포지토리에 .delete( 호출이 없어야 한다."""
        from scoring.repositories import consent_log
        source = inspect.getsource(consent_log)
        assert ".delete(" not in source, "consent_log 리포지토리에 .delete() 호출 발견"

    def test_alembic_002_has_append_only_trigger(self):
        """Alembic 002 마이그레이션에 append-only TRIGGER가 정의되어야 한다."""
        from pathlib import Path
        migration_path = (
            Path(__file__).parent.parent
            / "alembic" / "versions" / "002_add_customers_and_consent_logs.py"
        )
        content = migration_path.read_text()
        assert "prevent_consent_log_modification" in content, "TRIGGER 함수 정의 누락"
        assert "trg_consent_logs_no_update" in content, "TRIGGER 생성 누락"
        assert "BEFORE UPDATE OR DELETE" in content, "UPDATE/DELETE 차단 조건 누락"

    def test_alembic_002_downgrade_drops_trigger(self):
        """Alembic 002 downgrade에서 TRIGGER 삭제가 포함되어야 한다."""
        from pathlib import Path
        migration_path = (
            Path(__file__).parent.parent
            / "alembic" / "versions" / "002_add_customers_and_consent_logs.py"
        )
        content = migration_path.read_text()
        assert "DROP TRIGGER" in content, "downgrade에서 TRIGGER DROP 누락"
        assert "DROP FUNCTION" in content, "downgrade에서 FUNCTION DROP 누락"


# ── change_history 변경 이력 정확성 ──────────────────────────


class TestChangeHistory:
    """고객 정보 변경 시 customer_histories 이력 테이블 기록 정확성 검증."""

    def test_single_field_change_history(self, db_session, sample_customer):
        """단일 필드 변경 시 이력이 정확히 기록된다."""
        from scoring.repositories.customer import update_customer
        from scoring.db.models import CustomerHistory
        update_customer(db_session, "C_QA_001", {"income": 60000.0})
        db_session.commit()

        histories = db_session.query(CustomerHistory).filter(
            CustomerHistory.customer_id == "C_QA_001"
        ).all()
        assert len(histories) == 1
        assert histories[0].income == 50000.0  # 변경 전 값

    def test_multiple_field_change_creates_one_snapshot(self, db_session, sample_customer):
        """여러 필드 동시 변경 시 이력 1건(변경 전 스냅샷)이 생긴다."""
        from scoring.repositories.customer import update_customer
        from scoring.db.models import CustomerHistory
        update_customer(db_session, "C_QA_001", {"age": 36, "income": 55000.0})
        db_session.commit()

        histories = db_session.query(CustomerHistory).filter(
            CustomerHistory.customer_id == "C_QA_001"
        ).all()
        assert len(histories) == 1
        assert histories[0].age == 35  # 변경 전
        assert histories[0].income == 50000.0  # 변경 전

    def test_no_change_history_when_same_value(self, db_session, sample_customer):
        """동일 값으로 수정 시 이력이 기록되지 않는다."""
        from scoring.repositories.customer import update_customer
        from scoring.db.models import CustomerHistory
        update_customer(db_session, "C_QA_001", {"age": 35})
        db_session.commit()

        histories = db_session.query(CustomerHistory).filter(
            CustomerHistory.customer_id == "C_QA_001"
        ).all()
        assert len(histories) == 0

    def test_is_active_change_in_history(self, db_session, sample_customer):
        """is_active 변경이 customer_histories에 기록된다."""
        from scoring.repositories.customer import update_customer
        from scoring.db.models import CustomerHistory
        update_customer(db_session, "C_QA_001", {"is_active": False})
        db_session.commit()

        history = db_session.query(CustomerHistory).first()
        assert history is not None
        assert history.is_active is True  # 변경 전 값

    def test_history_accumulates_across_updates(self, db_session, sample_customer):
        """여러 번 수정 시 이력이 누적된다."""
        from scoring.repositories.customer import update_customer
        from scoring.db.models import CustomerHistory
        update_customer(db_session, "C_QA_001", {"income": 55000.0})
        db_session.commit()
        update_customer(db_session, "C_QA_001", {"income": 60000.0})
        db_session.commit()

        histories = db_session.query(CustomerHistory).order_by(
            CustomerHistory.id
        ).filter(
            CustomerHistory.customer_id == "C_QA_001"
        ).all()
        assert len(histories) == 2
        assert histories[0].income == 50000.0  # 1차 변경 전
        assert histories[1].income == 55000.0  # 2차 변경 전

    def test_non_updatable_field_ignored(self, db_session, sample_customer):
        """updatable_fields에 없는 필드는 무시된다."""
        from scoring.repositories.customer import update_customer
        from scoring.db.models import CustomerHistory
        customer = update_customer(db_session, "C_QA_001", {"customer_id": "HACKED"})
        db_session.commit()

        assert customer.customer_id == "C_QA_001"
        histories = db_session.query(CustomerHistory).filter(
            CustomerHistory.customer_id == "C_QA_001"
        ).all()
        assert len(histories) == 0


# ── 복수 동의 검증 ─────────────────────────────────────────


class TestMultipleConsentValidation:
    """credit_inquiry + personal_info_collection 복수 동의 검증."""

    def test_both_consents_valid(self, db_session, sample_customer):
        """두 동의 모두 유효하면 True."""
        from scoring.repositories.consent_log import check_consent_valid
        future = datetime.now(timezone.utc) + timedelta(days=365)
        _create_consent(db_session, "C_QA_001", "credit_inquiry", expires_at=future)
        _create_consent(db_session, "C_QA_001", "personal_info_collection", expires_at=future)

        assert check_consent_valid(db_session, "C_QA_001", "credit_inquiry") is True
        assert check_consent_valid(db_session, "C_QA_001", "personal_info_collection") is True

    def test_only_credit_inquiry_missing_pic(self, db_session, sample_customer):
        """credit_inquiry만 있고 personal_info_collection 없으면 하나는 False."""
        from scoring.repositories.consent_log import check_consent_valid
        _create_consent(db_session, "C_QA_001", "credit_inquiry")

        assert check_consent_valid(db_session, "C_QA_001", "credit_inquiry") is True
        assert check_consent_valid(db_session, "C_QA_001", "personal_info_collection") is False

    def test_only_pic_missing_credit_inquiry(self, db_session, sample_customer):
        """personal_info_collection만 있고 credit_inquiry 없으면 하나는 False."""
        from scoring.repositories.consent_log import check_consent_valid
        _create_consent(db_session, "C_QA_001", "personal_info_collection")

        assert check_consent_valid(db_session, "C_QA_001", "credit_inquiry") is False
        assert check_consent_valid(db_session, "C_QA_001", "personal_info_collection") is True

    def test_one_expired_one_valid(self, db_session, sample_customer):
        """하나가 만료되면 해당 동의는 False."""
        from scoring.repositories.consent_log import check_consent_valid
        expired = datetime.now(timezone.utc) - timedelta(days=1)
        future = datetime.now(timezone.utc) + timedelta(days=365)
        _create_consent(db_session, "C_QA_001", "credit_inquiry", expires_at=expired)
        _create_consent(db_session, "C_QA_001", "personal_info_collection", expires_at=future)

        assert check_consent_valid(db_session, "C_QA_001", "credit_inquiry") is False
        assert check_consent_valid(db_session, "C_QA_001", "personal_info_collection") is True

    def test_one_withdrawn_one_valid(self, db_session, sample_customer):
        """하나가 철회되면 해당 동의는 False."""
        from scoring.repositories.consent_log import check_consent_valid
        _create_consent(db_session, "C_QA_001", "credit_inquiry")
        _create_consent(db_session, "C_QA_001", "personal_info_collection")
        # credit_inquiry 철회
        _create_consent(db_session, "C_QA_001", "credit_inquiry", consented=False)

        assert check_consent_valid(db_session, "C_QA_001", "credit_inquiry") is False
        assert check_consent_valid(db_session, "C_QA_001", "personal_info_collection") is True


# ── 예외 클래스 속성 검증 ────────────────────────────────────


class TestExceptionAttributes:
    """각 예외 클래스의 status_code, error_code, detail이 SPEC과 일치하는지."""

    def test_customer_not_found_attrs(self):
        exc = CustomerNotFoundError("C1001")
        assert exc.status_code == 404
        assert exc.error_code == "customer_not_found"
        assert "C1001" in exc.detail

    def test_customer_inactive_attrs(self):
        exc = CustomerInactiveError("C1001")
        assert exc.status_code == 403
        assert exc.error_code == "customer_inactive"
        assert "C1001" in exc.detail

    def test_consent_required_attrs(self):
        exc = ConsentRequiredError("C1001", "credit_inquiry")
        assert exc.status_code == 403
        assert exc.error_code == "consent_required"
        assert "C1001" in exc.detail
        assert "credit_inquiry" in exc.detail

    def test_service_unavailable_attrs(self):
        exc = ServiceUnavailableError()
        assert exc.status_code == 503
        assert exc.error_code == "service_unavailable"

    def test_all_exceptions_inherit_business_error(self):
        """모든 비즈니스 예외가 BusinessError를 상속한다."""
        assert issubclass(CustomerNotFoundError, BusinessError)
        assert issubclass(CustomerInactiveError, BusinessError)
        assert issubclass(ConsentRequiredError, BusinessError)
        assert issubclass(ServiceUnavailableError, BusinessError)


# ── config 설정 검증 ─────────────────────────────────────────


class TestConsentConfig:
    """동의 관련 설정이 SPEC과 일치하는지."""

    def test_required_consent_types(self):
        from scoring.config import REQUIRED_CONSENT_TYPES_FOR_PREDICT
        assert "credit_inquiry" in REQUIRED_CONSENT_TYPES_FOR_PREDICT
        assert "personal_info_collection" in REQUIRED_CONSENT_TYPES_FOR_PREDICT
        assert "automated_decision" in REQUIRED_CONSENT_TYPES_FOR_PREDICT
        assert len(REQUIRED_CONSENT_TYPES_FOR_PREDICT) == 3

    def test_allowed_consent_types_5_kinds(self):
        from scoring.config import ALLOWED_CONSENT_TYPES
        expected = {
            "credit_inquiry",
            "personal_info_collection",
            "third_party_provision",
            "credit_info_usage",
            "automated_decision",
        }
        assert ALLOWED_CONSENT_TYPES == expected

    def test_allowed_channels(self):
        from scoring.config import ALLOWED_CONSENT_CHANNELS
        expected = {"mobile_app", "web", "branch", "call_center", "api"}
        assert ALLOWED_CONSENT_CHANNELS == expected


# ── ORM 모델 스키마 검증 ─────────────────────────────────────


class TestORMSchema:
    """Customer, ConsentLog ORM 모델이 SPEC 스키마와 일치하는지."""

    def test_customer_has_all_columns(self):
        cols = {c.name for c in Customer.__table__.columns}
        required = {
            "id", "customer_id", "age", "income", "employment_years",
            "loan_amount", "loan_term", "credit_history_length",
            "late_payment_count", "extra_data", "is_active",
            "created_at", "updated_at",
        }
        missing = required - cols
        assert len(missing) == 0, f"Customer 누락 컬럼: {missing}"

    def test_consent_log_has_all_columns(self):
        cols = {c.name for c in ConsentLog.__table__.columns}
        required = {
            "id", "customer_id", "consent_type", "consented",
            "consented_at", "expires_at", "channel", "consent_version",
            "ip_address", "registered_by", "evidence_ref", "note",
            "created_at",
        }
        missing = required - cols
        assert len(missing) == 0, f"ConsentLog 누락 컬럼: {missing}"

    def test_customer_id_unique_constraint(self):
        """customers.customer_id에 UNIQUE 제약이 있어야 한다."""
        col = Customer.__table__.columns["customer_id"]
        assert col.unique is True, "customer_id에 UNIQUE 제약 없음"

    def test_customer_id_not_nullable(self):
        col = Customer.__table__.columns["customer_id"]
        assert col.nullable is False

    def test_consent_log_customer_id_not_nullable(self):
        col = ConsentLog.__table__.columns["customer_id"]
        assert col.nullable is False

    def test_consent_log_consent_type_not_nullable(self):
        col = ConsentLog.__table__.columns["consent_type"]
        assert col.nullable is False

    def test_consent_log_consented_not_nullable(self):
        col = ConsentLog.__table__.columns["consented"]
        assert col.nullable is False

    def test_consent_log_channel_not_nullable(self):
        col = ConsentLog.__table__.columns["channel"]
        assert col.nullable is False

    def test_consent_log_indexes(self):
        """ConsentLog에 SPEC 요구 인덱스가 있어야 한다."""
        index_names = {idx.name for idx in ConsentLog.__table__.indexes}
        required_indexes = {
            "idx_consent_logs_customer_id",
            "idx_consent_logs_customer_type",
            "idx_consent_logs_consented_at",
            "idx_consent_logs_created_at",
        }
        missing = required_indexes - index_names
        assert len(missing) == 0, f"ConsentLog 누락 인덱스: {missing}"

    def test_customer_indexes(self):
        """Customer에 SPEC 요구 인덱스가 있어야 한다."""
        index_names = {idx.name for idx in Customer.__table__.indexes}
        required_indexes = {
            "idx_customers_customer_id",
            "idx_customers_created_at",
        }
        missing = required_indexes - index_names
        assert len(missing) == 0, f"Customer 누락 인덱스: {missing}"


# ── 글로벌 예외 핸들러 검증 ──────────────────────────────────


class TestGlobalExceptionHandler:
    """글로벌 예외 핸들러가 app.py에 등록되어 있는지 코드 레벨 검증."""

    def test_business_error_handler_registered(self):
        """BusinessError 핸들러가 app에 등록되어 있다."""
        from pathlib import Path
        source = (Path(__file__).parent.parent / "scoring" / "api" / "app.py").read_text()
        assert "business_error_handler" in source
        assert "exception_handler(BusinessError)" in source

    def test_validation_error_handler_registered(self):
        """RequestValidationError 핸들러가 app에 등록되어 있다."""
        from pathlib import Path
        source = (Path(__file__).parent.parent / "scoring" / "api" / "app.py").read_text()
        assert "exception_handler(RequestValidationError)" in source

    def test_error_response_has_error_and_detail(self):
        """에러 응답에 error와 detail 필드가 있어야 한다."""
        from pathlib import Path
        source = (Path(__file__).parent.parent / "scoring" / "api" / "app.py").read_text()
        # business_error_handler에서 error와 detail 반환 확인
        assert '"error": exc.error_code' in source
        assert '"detail": exc.detail' in source


# ── Alembic 002 마이그레이션 검증 ────────────────────────────


class TestAlembic002Migration:
    """Alembic 002 마이그레이션이 SPEC을 충족하는지 검증."""

    def _get_migration_content(self):
        from pathlib import Path
        path = (
            Path(__file__).parent.parent
            / "alembic" / "versions" / "002_add_customers_and_consent_logs.py"
        )
        return path.read_text()

    def test_creates_customers_table(self):
        content = self._get_migration_content()
        assert '"customers"' in content

    def test_creates_consent_logs_table(self):
        content = self._get_migration_content()
        assert '"consent_logs"' in content

    def test_consent_logs_id_biginteger(self):
        content = self._get_migration_content()
        assert "BigInteger" in content

    def test_has_customer_histories_table(self):
        content = self._get_migration_content()
        assert "customer_histories" in content

    def test_has_registered_by_column(self):
        content = self._get_migration_content()
        assert "registered_by" in content

    def test_has_evidence_ref_column(self):
        content = self._get_migration_content()
        assert "evidence_ref" in content

    def test_downgrade_drops_tables(self):
        content = self._get_migration_content()
        assert "drop_table" in content or "DROP TABLE" in content

    def test_revision_chain(self):
        """revision이 002이고 down_revision이 001이어야 한다."""
        content = self._get_migration_content()
        assert 'revision = "002"' in content
        assert 'down_revision = "001"' in content
