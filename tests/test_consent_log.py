"""
동의 이력 리포지토리 단위 테스트

SQLite in-memory DB를 사용하여 동의 CRUD 및 유효성 판정 로직을 검증한다.
"""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from scoring.db.models import Base, ConsentLog, Customer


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
    customer = create_customer(db_session, "C1001", age=35)
    db_session.commit()
    return customer


class TestCreateConsentLog:
    """동의 등록 테스트."""

    def test_create_consent_log_success(self, db_session, sample_customer):
        """동의 등록이 정상 동작한다."""
        from scoring.repositories.consent_log import create_consent_log
        log = create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc),
            channel="mobile_app",
            expires_at=datetime.now(timezone.utc) + timedelta(days=365),
            consent_version="v1.0",
            ip_address="192.168.1.100",
            registered_by="api_key:admin_01",
            evidence_ref="dms://consent/2026/04/C1001_credit_inquiry_v1.pdf",
        )
        db_session.commit()

        assert log.id is not None
        assert log.customer_id == "C1001"
        assert log.consent_type == "credit_inquiry"
        assert log.consented is True
        assert log.channel == "mobile_app"
        assert log.registered_by == "api_key:admin_01"
        assert log.evidence_ref == "dms://consent/2026/04/C1001_credit_inquiry_v1.pdf"

    def test_create_withdrawal_consent(self, db_session, sample_customer):
        """동의 철회(consented=FALSE)가 정상 등록된다."""
        from scoring.repositories.consent_log import create_consent_log
        log = create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=False,
            consented_at=datetime.now(timezone.utc),
            channel="web",
        )
        db_session.commit()

        assert log.consented is False

    def test_create_consent_without_expiry(self, db_session, sample_customer):
        """만료일 없이(무기한) 동의 등록이 가능하다."""
        from scoring.repositories.consent_log import create_consent_log
        log = create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="personal_info_collection",
            consented=True,
            consented_at=datetime.now(timezone.utc),
            channel="branch",
        )
        db_session.commit()

        assert log.expires_at is None


class TestCheckConsentValid:
    """동의 유효성 판정 테스트."""

    def test_no_consent_returns_false(self, db_session, sample_customer):
        """동의 이력이 없으면 False를 반환한다."""
        from scoring.repositories.consent_log import check_consent_valid
        assert check_consent_valid(db_session, "C1001", "credit_inquiry") is False

    def test_valid_consent_returns_true(self, db_session, sample_customer):
        """유효한 동의가 있으면 True를 반환한다."""
        from scoring.repositories.consent_log import check_consent_valid, create_consent_log
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc),
            channel="mobile_app",
            expires_at=datetime.now(timezone.utc) + timedelta(days=365),
        )
        db_session.commit()

        assert check_consent_valid(db_session, "C1001", "credit_inquiry") is True

    def test_expired_consent_returns_false(self, db_session, sample_customer):
        """만료된 동의는 False를 반환한다."""
        from scoring.repositories.consent_log import check_consent_valid, create_consent_log
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc) - timedelta(days=400),
            channel="mobile_app",
            expires_at=datetime.now(timezone.utc) - timedelta(days=1),
        )
        db_session.commit()

        assert check_consent_valid(db_session, "C1001", "credit_inquiry") is False

    def test_withdrawn_consent_returns_false(self, db_session, sample_customer):
        """철회된 동의는 False를 반환한다."""
        from scoring.repositories.consent_log import check_consent_valid, create_consent_log

        # 동의
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc) - timedelta(days=30),
            channel="mobile_app",
        )
        db_session.commit()

        # 철회
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=False,
            consented_at=datetime.now(timezone.utc),
            channel="web",
        )
        db_session.commit()

        assert check_consent_valid(db_session, "C1001", "credit_inquiry") is False

    def test_re_consent_after_withdrawal_returns_true(self, db_session, sample_customer):
        """철회 후 재동의 시 True를 반환한다."""
        from scoring.repositories.consent_log import check_consent_valid, create_consent_log

        # 동의
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc) - timedelta(days=30),
            channel="mobile_app",
        )
        db_session.commit()

        # 철회
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=False,
            consented_at=datetime.now(timezone.utc) - timedelta(days=15),
            channel="web",
        )
        db_session.commit()

        # 재동의
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc),
            channel="mobile_app",
            expires_at=datetime.now(timezone.utc) + timedelta(days=365),
        )
        db_session.commit()

        assert check_consent_valid(db_session, "C1001", "credit_inquiry") is True

    def test_no_expiry_means_valid(self, db_session, sample_customer):
        """expires_at이 NULL이면 무기한 유효하다."""
        from scoring.repositories.consent_log import check_consent_valid, create_consent_log
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc),
            channel="mobile_app",
            expires_at=None,
        )
        db_session.commit()

        assert check_consent_valid(db_session, "C1001", "credit_inquiry") is True


class TestGetConsentHistory:
    """동의 이력 조회 테스트."""

    def test_get_history_by_customer(self, db_session, sample_customer):
        """고객별 동의 이력 조회가 정상 동작한다."""
        from scoring.repositories.consent_log import create_consent_log, get_consent_history

        for ctype in ["credit_inquiry", "personal_info_collection"]:
            create_consent_log(
                db=db_session,
                customer_id="C1001",
                consent_type=ctype,
                consented=True,
                consented_at=datetime.now(timezone.utc),
                channel="mobile_app",
            )
        db_session.commit()

        logs = get_consent_history(db=db_session, customer_id="C1001")
        assert len(logs) == 2

    def test_get_history_by_type_filter(self, db_session, sample_customer):
        """동의 유형별 필터링이 정상 동작한다."""
        from scoring.repositories.consent_log import create_consent_log, get_consent_history

        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc),
            channel="mobile_app",
        )
        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="personal_info_collection",
            consented=True,
            consented_at=datetime.now(timezone.utc),
            channel="mobile_app",
        )
        db_session.commit()

        logs = get_consent_history(
            db=db_session, customer_id="C1001", consent_type="credit_inquiry"
        )
        assert len(logs) == 1
        assert logs[0].consent_type == "credit_inquiry"

    def test_get_history_pagination(self, db_session, sample_customer):
        """페이지네이션이 정상 동작한다."""
        from scoring.repositories.consent_log import create_consent_log, get_consent_history

        for i in range(5):
            create_consent_log(
                db=db_session,
                customer_id="C1001",
                consent_type="credit_inquiry",
                consented=True,
                consented_at=datetime.now(timezone.utc),
                channel="mobile_app",
            )
        db_session.commit()

        page1 = get_consent_history(db=db_session, customer_id="C1001", limit=3, offset=0)
        page2 = get_consent_history(db=db_session, customer_id="C1001", limit=3, offset=3)
        assert len(page1) == 3
        assert len(page2) == 2


class TestCountConsents:
    """동의 건수 조회 테스트."""

    def test_count_consents(self, db_session, sample_customer):
        """동의 건수 조회가 정상 동작한다."""
        from scoring.repositories.consent_log import count_consents, create_consent_log

        for _ in range(3):
            create_consent_log(
                db=db_session,
                customer_id="C1001",
                consent_type="credit_inquiry",
                consented=True,
                consented_at=datetime.now(timezone.utc),
                channel="mobile_app",
            )
        db_session.commit()

        total = count_consents(db=db_session, customer_id="C1001")
        assert total == 3


class TestGetLatestConsent:
    """최신 동의 조회 테스트."""

    def test_latest_consent_is_most_recent(self, db_session, sample_customer):
        """최신 동의 레코드를 올바르게 반환한다 (id DESC)."""
        from scoring.repositories.consent_log import create_consent_log, get_latest_consent

        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=True,
            consented_at=datetime.now(timezone.utc) - timedelta(days=30),
            channel="mobile_app",
        )
        db_session.commit()

        create_consent_log(
            db=db_session,
            customer_id="C1001",
            consent_type="credit_inquiry",
            consented=False,
            consented_at=datetime.now(timezone.utc),
            channel="web",
        )
        db_session.commit()

        latest = get_latest_consent(db_session, "C1001", "credit_inquiry")
        assert latest is not None
        assert latest.consented is False

    def test_latest_consent_none_when_no_records(self, db_session, sample_customer):
        """동의 이력이 없을 때 None을 반환한다."""
        from scoring.repositories.consent_log import get_latest_consent
        latest = get_latest_consent(db_session, "C1001", "credit_inquiry")
        assert latest is None
