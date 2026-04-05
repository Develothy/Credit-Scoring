"""
고객 리포지토리 단위 테스트

SQLite in-memory DB를 사용하여 고객 CRUD + 이력 테이블 로직을 검증한다.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from scoring.db.models import Base, Customer, CustomerHistory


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


class TestCreateCustomer:
    """고객 생성 테스트."""

    def test_create_customer_success(self, db_session):
        """고객 등록이 정상 동작한다."""
        from scoring.repositories.customer import create_customer
        customer = create_customer(
            db_session, "C1001", age=35, income=50000.0,
            employment_years=5, loan_amount=10000.0, loan_term=36,
            credit_history_length=10, late_payment_count=0,
        )
        db_session.commit()

        assert customer.customer_id == "C1001"
        assert customer.age == 35
        assert customer.income == 50000.0
        assert customer.is_active is True
        assert customer.created_at is not None
        assert customer.updated_at is not None

    def test_create_customer_minimal(self, db_session):
        """최소 필수 필드만으로 고객 등록이 가능하다."""
        from scoring.repositories.customer import create_customer
        customer = create_customer(db_session, "C1002")
        db_session.commit()

        assert customer.customer_id == "C1002"
        assert customer.age is None
        assert customer.is_active is True

    def test_create_duplicate_customer_raises(self, db_session):
        """customer_id 중복 시 IntegrityError가 발생한다."""
        from scoring.repositories.customer import create_customer
        create_customer(db_session, "C1001")
        db_session.commit()

        with pytest.raises(Exception):
            create_customer(db_session, "C1001")
            db_session.commit()


class TestGetCustomer:
    """고객 조회 테스트."""

    def test_get_existing_customer(self, db_session):
        """존재하는 고객 조회가 정상 동작한다."""
        from scoring.repositories.customer import create_customer, get_customer_by_id
        create_customer(db_session, "C1001", age=35)
        db_session.commit()

        customer = get_customer_by_id(db_session, "C1001")
        assert customer is not None
        assert customer.customer_id == "C1001"
        assert customer.age == 35

    def test_get_nonexistent_customer_returns_none(self, db_session):
        """존재하지 않는 고객 조회 시 None을 반환한다."""
        from scoring.repositories.customer import get_customer_by_id
        customer = get_customer_by_id(db_session, "C9999")
        assert customer is None


class TestUpdateCustomer:
    """고객 수정 테스트."""

    def test_update_customer_fields(self, db_session):
        """고객 필드 수정이 정상 동작한다."""
        from scoring.repositories.customer import create_customer, update_customer
        create_customer(db_session, "C1001", age=35, income=50000.0)
        db_session.commit()

        customer = update_customer(db_session, "C1001", {"income": 55000.0})
        db_session.commit()

        assert customer is not None
        assert customer.income == 55000.0

    def test_update_creates_history_record(self, db_session):
        """변경 시 customer_histories에 변경 전 스냅샷이 INSERT된다."""
        from scoring.repositories.customer import create_customer, update_customer
        create_customer(db_session, "C1001", age=35, income=50000.0)
        db_session.commit()

        update_customer(db_session, "C1001", {"income": 55000.0})
        db_session.commit()

        histories = db_session.query(CustomerHistory).filter(
            CustomerHistory.customer_id == "C1001"
        ).all()
        assert len(histories) == 1
        assert histories[0].income == 50000.0  # 변경 전 값
        assert histories[0].age == 35

    def test_update_multiple_fields_creates_one_history(self, db_session):
        """여러 필드 변경 시 이력 1건(변경 전 스냅샷)이 생긴다."""
        from scoring.repositories.customer import create_customer, update_customer
        create_customer(db_session, "C1001", age=35, income=50000.0)
        db_session.commit()

        update_customer(db_session, "C1001", {"age": 36, "income": 55000.0})
        db_session.commit()

        histories = db_session.query(CustomerHistory).filter(
            CustomerHistory.customer_id == "C1001"
        ).all()
        assert len(histories) == 1
        assert histories[0].age == 35  # 변경 전
        assert histories[0].income == 50000.0  # 변경 전

    def test_update_same_value_no_history(self, db_session):
        """값이 변경되지 않으면 이력이 기록되지 않는다."""
        from scoring.repositories.customer import create_customer, update_customer
        create_customer(db_session, "C1001", age=35)
        db_session.commit()

        update_customer(db_session, "C1001", {"age": 35})
        db_session.commit()

        histories = db_session.query(CustomerHistory).filter(
            CustomerHistory.customer_id == "C1001"
        ).all()
        assert len(histories) == 0

    def test_update_nonexistent_customer_returns_none(self, db_session):
        """존재하지 않는 고객 수정 시 None을 반환한다."""
        from scoring.repositories.customer import update_customer
        result = update_customer(db_session, "C9999", {"age": 30})
        assert result is None

    def test_update_accumulates_history(self, db_session):
        """여러 번 수정 시 이력이 누적된다."""
        from scoring.repositories.customer import create_customer, update_customer
        create_customer(db_session, "C1001", age=35, income=50000.0)
        db_session.commit()

        update_customer(db_session, "C1001", {"income": 55000.0})
        db_session.commit()
        update_customer(db_session, "C1001", {"income": 60000.0})
        db_session.commit()

        histories = db_session.query(CustomerHistory).order_by(
            CustomerHistory.id
        ).filter(
            CustomerHistory.customer_id == "C1001"
        ).all()
        assert len(histories) == 2
        assert histories[0].income == 50000.0  # 1차 변경 전
        assert histories[1].income == 55000.0  # 2차 변경 전

    def test_update_records_changed_by(self, db_session):
        """changed_by가 정확히 기록된다."""
        from scoring.repositories.customer import create_customer, update_customer
        create_customer(db_session, "C1001", age=35)
        db_session.commit()

        update_customer(
            db_session, "C1001", {"age": 36},
            changed_by="admin", change_reason="정보 갱신",
        )
        db_session.commit()

        history = db_session.query(CustomerHistory).first()
        assert history.changed_by == "admin"
        assert history.change_reason == "정보 갱신"


class TestDeactivateCustomer:
    """고객 비활성화 테스트."""

    def test_deactivate_customer(self, db_session):
        """고객 비활성화가 정상 동작한다."""
        from scoring.repositories.customer import create_customer, deactivate_customer
        create_customer(db_session, "C1001")
        db_session.commit()

        customer = deactivate_customer(db_session, "C1001")
        db_session.commit()

        assert customer.is_active is False

    def test_deactivate_creates_history(self, db_session):
        """비활성화가 customer_histories에 기록된다."""
        from scoring.repositories.customer import create_customer, deactivate_customer
        create_customer(db_session, "C1001")
        db_session.commit()

        deactivate_customer(db_session, "C1001")
        db_session.commit()

        history = db_session.query(CustomerHistory).first()
        assert history is not None
        assert history.is_active is True  # 변경 전 값
        assert history.change_reason == "비활성화"


class TestGetCustomerHistory:
    """고객 이력 조회 테스트."""

    def test_get_history(self, db_session):
        """고객 변경 이력 조회가 정상 동작한다."""
        from scoring.repositories.customer import (
            create_customer, update_customer, get_customer_history
        )
        create_customer(db_session, "C1001", age=35, income=50000.0)
        db_session.commit()

        update_customer(db_session, "C1001", {"income": 55000.0})
        db_session.commit()
        update_customer(db_session, "C1001", {"income": 60000.0})
        db_session.commit()

        histories = get_customer_history(db_session, "C1001")
        assert len(histories) == 2

    def test_get_history_empty(self, db_session):
        """변경 이력이 없으면 빈 리스트를 반환한다."""
        from scoring.repositories.customer import create_customer, get_customer_history
        create_customer(db_session, "C1001")
        db_session.commit()

        histories = get_customer_history(db_session, "C1001")
        assert histories == []
