"""
예측 이력 저장 테스트

append-only 정책 준수, 이력 필드 정확성, 감사 조회를 검증한다.
"""

import uuid
from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from scoring.db.models import Base, PredictionLog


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


class TestPredictionLogIntegrity:
    """예측 이력 무결성 테스트."""

    def test_all_required_fields_stored(self, db_session):
        """모든 필수 필드가 정확히 저장되는지 확인"""
        from scoring.repositories.prediction_log import create_prediction_log

        log = create_prediction_log(
            db_session,
            customer_id="CUST_12345",
            accessed_by="api-key-admin",
            action_type="predict",
            model_version="v3",
            input_data={"age": 35, "income": 50000.0},
            probability_of_default=0.1234,
            risk_grade="LOW",
            feature_contributions={"age": -0.05, "income": -0.03},
            response_time_ms=42,
            client_ip="192.168.1.100",
        )
        db_session.commit()

        result = db_session.query(PredictionLog).first()
        assert result.customer_id == "CUST_12345"
        assert result.accessed_by == "api-key-admin"
        assert result.action_type == "predict"
        assert result.model_version == "v3"
        assert result.input_data == {"age": 35, "income": 50000.0}
        assert result.probability_of_default == 0.1234
        assert result.risk_grade == "LOW"
        assert result.feature_contributions == {"age": -0.05, "income": -0.03}
        assert result.response_time_ms == 42
        assert result.client_ip == "192.168.1.100"

    def test_response_time_reasonable_range(self, db_session):
        """response_time_ms가 합리적 범위(0 < t < 10000)인지 확인"""
        from scoring.repositories.prediction_log import create_prediction_log

        log = create_prediction_log(
            db_session, accessed_by="key", model_version="v1",
            input_data={}, probability_of_default=0.5,
            risk_grade="MEDIUM", feature_contributions={},
            response_time_ms=150,
        )
        db_session.commit()
        assert 0 < log.response_time_ms < 10000

    def test_no_delete_or_update_in_code(self):
        """prediction_log 리포지토리에 DELETE/UPDATE 쿼리가 없는지 확인"""
        import inspect
        from scoring.repositories import prediction_log as module

        source = inspect.getsource(module)
        # DELETE/UPDATE 키워드가 SQL 쿼리에 사용되지 않아야 함
        assert ".delete(" not in source.lower()
        assert ".update(" not in source.lower()

    def test_request_id_is_uuid(self, db_session):
        """request_id가 유효한 UUID 형식인지 확인"""
        from scoring.repositories.prediction_log import create_prediction_log

        log = create_prediction_log(
            db_session, accessed_by="key", model_version="v1",
            input_data={}, probability_of_default=0.5,
            risk_grade="MEDIUM", feature_contributions={},
            response_time_ms=10,
        )
        db_session.commit()

        # UUID 형식 검증
        parsed = uuid.UUID(log.request_id)
        assert str(parsed) == log.request_id


class TestAuditQuery:
    """감사 조회 테스트."""

    def test_query_by_customer_id(self, db_session):
        """고객 ID 기반 이력 조회"""
        from scoring.repositories.prediction_log import (
            create_prediction_log,
            get_prediction_history,
        )

        for i in range(5):
            create_prediction_log(
                db_session,
                customer_id="TARGET_CUST" if i < 3 else "OTHER",
                accessed_by="key",
                model_version="v1",
                input_data={"index": i},
                probability_of_default=0.1,
                risk_grade="VERY_LOW",
                feature_contributions={},
                response_time_ms=10,
            )
        db_session.commit()

        target_logs = get_prediction_history(db_session, customer_id="TARGET_CUST")
        assert len(target_logs) == 3

    def test_query_by_accessed_by(self, db_session):
        """접속자별 이력 조회 (ISMS-P 2.9.4)"""
        from scoring.repositories.prediction_log import (
            create_prediction_log,
            get_prediction_history,
        )

        create_prediction_log(
            db_session, accessed_by="admin-key",
            model_version="v1", input_data={},
            probability_of_default=0.1, risk_grade="VERY_LOW",
            feature_contributions={}, response_time_ms=10,
        )
        create_prediction_log(
            db_session, accessed_by="user-key",
            model_version="v1", input_data={},
            probability_of_default=0.2, risk_grade="LOW",
            feature_contributions={}, response_time_ms=15,
        )
        db_session.commit()

        admin_logs = get_prediction_history(db_session, accessed_by="admin-key")
        assert len(admin_logs) == 1

    def test_count_predictions(self, db_session):
        """예측 건수 조회"""
        from scoring.repositories.prediction_log import (
            count_predictions,
            create_prediction_log,
        )

        for _ in range(7):
            create_prediction_log(
                db_session, accessed_by="key",
                model_version="v1", input_data={},
                probability_of_default=0.1, risk_grade="VERY_LOW",
                feature_contributions={}, response_time_ms=10,
            )
        db_session.commit()

        assert count_predictions(db_session) == 7
