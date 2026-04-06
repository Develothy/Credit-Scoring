"""
outcome_log 리포지토리 테스트

outcome_logs 테이블에 대한 CRUD 및 조회 기능을 검증한다.
"""

import os
import pytest
from datetime import datetime, timezone

os.environ.setdefault("TESTING", "1")

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from scoring.db.models import Base, OutcomeLog
from scoring.repositories.outcome_log import (
    count_outcomes,
    create_outcome_log,
    create_outcome_logs_bulk,
    get_outcomes_by_model_and_period,
    get_outcomes_for_backtest,
)


@pytest.fixture
def db_session():
    """테스트용 SQLite 인메모리 DB 세션."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    engine.dispose()


def _make_outcome(
    customer_id="TEST_001",
    model_version="v1",
    predicted_pd=0.15,
    predicted_grade="LOW",
    actual_default=False,
    observation_period="12m",
    prediction_log_id=None,
):
    """테스트용 outcome 데이터를 생성한다."""
    now = datetime.now(timezone.utc)
    return {
        "prediction_log_id": prediction_log_id,
        "customer_id": customer_id,
        "model_version": model_version,
        "predicted_pd": predicted_pd,
        "predicted_grade": predicted_grade,
        "actual_default": actual_default,
        "prediction_date": now,
        "observation_date": now,
        "observation_period": observation_period,
    }


class TestCreateOutcomeLog:
    """단건 outcome 생성 테스트."""

    def test_create_single_outcome(self, db_session):
        """단건 outcome을 생성할 수 있다."""
        data = _make_outcome()
        log = create_outcome_log(db_session, data)
        db_session.commit()

        assert log.id is not None
        assert log.customer_id == "TEST_001"
        assert log.actual_default is False
        assert log.observation_period == "12m"

    def test_create_outcome_with_default_true(self, db_session):
        """부도 outcome을 생성할 수 있다."""
        data = _make_outcome(actual_default=True)
        log = create_outcome_log(db_session, data)
        db_session.commit()

        assert log.actual_default is True


class TestCreateOutcomeLogsBulk:
    """벌크 outcome 생성 테스트."""

    def test_bulk_create(self, db_session):
        """벌크로 outcome을 생성할 수 있다."""
        outcomes = [
            _make_outcome(customer_id=f"C_{i}", observation_period=period)
            for i in range(5)
            for period in ["3m", "6m", "12m"]
        ]
        count = create_outcome_logs_bulk(db_session, outcomes)
        db_session.commit()

        assert count == 15

    def test_bulk_create_empty(self, db_session):
        """빈 리스트로 벌크 생성 시 0을 반환한다."""
        count = create_outcome_logs_bulk(db_session, [])
        assert count == 0


class TestGetOutcomes:
    """outcome 조회 테스트."""

    def test_get_by_model_and_period(self, db_session):
        """모델 버전과 관측 기간으로 조회한다."""
        for period in ["3m", "6m", "12m"]:
            create_outcome_log(db_session, _make_outcome(observation_period=period))
        db_session.commit()

        results = get_outcomes_by_model_and_period(db_session, "v1", "12m")
        assert len(results) == 1
        assert results[0].observation_period == "12m"

    def test_get_for_backtest(self, db_session):
        """백테스트 리포트용 조회."""
        for i in range(3):
            create_outcome_log(db_session, _make_outcome(
                customer_id=f"C_{i}",
                predicted_pd=0.1 * (i + 1),
                actual_default=(i == 2),
                observation_period="12m",
            ))
        db_session.commit()

        results = get_outcomes_for_backtest(db_session, "v1", "12m")
        assert len(results) == 3
        # 각 결과는 (predicted_pd, predicted_grade, actual_default)
        pds = [r[0] for r in results]
        assert len(pds) == 3


class TestCountOutcomes:
    """outcome 건수 조회 테스트."""

    def test_count_all(self, db_session):
        """전체 건수를 반환한다."""
        for i in range(5):
            create_outcome_log(db_session, _make_outcome(customer_id=f"C_{i}"))
        db_session.commit()

        assert count_outcomes(db_session) == 5

    def test_count_by_model_version(self, db_session):
        """모델 버전별 건수를 반환한다."""
        create_outcome_log(db_session, _make_outcome(model_version="v1"))
        create_outcome_log(db_session, _make_outcome(model_version="v2", customer_id="C_2"))
        db_session.commit()

        assert count_outcomes(db_session, model_version="v1") == 1
        assert count_outcomes(db_session, model_version="v2") == 1


class TestUniqueConstraint:
    """UNIQUE 제약 테스트."""

    def test_same_prediction_different_periods(self, db_session):
        """같은 prediction_log_id라도 다른 observation_period면 허용된다."""
        # prediction_log_id=None은 unique 제약에서 제외됨 (NULL은 unique 적용 안 됨)
        for period in ["3m", "6m", "12m"]:
            create_outcome_log(db_session, _make_outcome(
                observation_period=period,
                prediction_log_id=None,
            ))
        db_session.commit()

        assert count_outcomes(db_session) == 3
