"""
DB 모델 및 리포지토리 단위 테스트

SQLite in-memory DB를 사용하여 PostgreSQL 의존성 없이 테스트한다.
"""

import os
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from scoring.db.models import (
    Base,
    DataSnapshot,
    FeatureChangeLog,
    FeatureDefinition,
    FeatureValue,
    ModelRegistry,
    PredictionLog,
)


@pytest.fixture
def db_session():
    """SQLite in-memory DB 세션을 제공한다."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    engine.dispose()


class TestFeatureDefinition:
    """feature_definitions 테이블 테스트."""

    def test_create_feature(self, db_session):
        """피처 정의 생성"""
        feature = FeatureDefinition(
            feature_name="age",
            feature_type="raw",
            data_type="int",
            description="나이",
            fss_category="인구통계",
            is_active=True,
        )
        db_session.add(feature)
        db_session.commit()

        result = db_session.query(FeatureDefinition).filter_by(feature_name="age").first()
        assert result is not None
        assert result.feature_name == "age"
        assert result.feature_type == "raw"
        assert result.is_active is True

    def test_unique_feature_name(self, db_session):
        """feature_name 유니크 제약조건"""
        f1 = FeatureDefinition(feature_name="age", feature_type="raw", data_type="int")
        db_session.add(f1)
        db_session.commit()

        f2 = FeatureDefinition(feature_name="age", feature_type="raw", data_type="int")
        db_session.add(f2)
        with pytest.raises(Exception):
            db_session.commit()


class TestDataSnapshot:
    """data_snapshots 테이블 테스트."""

    def test_create_snapshot(self, db_session):
        """스냅샷 생성"""
        snapshot = DataSnapshot(
            snapshot_name="test_snapshot",
            data_source="synthetic",
            row_count=1000,
            feature_list=["age", "income"],
            default_rate=0.12,
            data_hash="abc123" * 10 + "abcd",
            feature_statistics={"age": {"mean": 40.0}},
            class_distribution={"default_0": 880, "default_1": 120},
        )
        db_session.add(snapshot)
        db_session.commit()

        result = db_session.query(DataSnapshot).first()
        assert result.snapshot_name == "test_snapshot"
        assert result.row_count == 1000
        assert result.feature_statistics["age"]["mean"] == 40.0

    def test_feature_values_relationship(self, db_session):
        """스냅샷-피처 통계 관계"""
        snapshot = DataSnapshot(
            snapshot_name="snap1",
            data_source="test",
            row_count=100,
            feature_list=["age"],
            default_rate=0.1,
            data_hash="h" * 64,
        )
        db_session.add(snapshot)
        db_session.flush()

        fv = FeatureValue(
            snapshot_id=snapshot.id,
            feature_name="age",
            min_value=18.0,
            max_value=100.0,
            mean_value=40.0,
            median_value=39.0,
            std_value=12.0,
            null_count=0,
            null_rate=0.0,
        )
        db_session.add(fv)
        db_session.commit()

        assert len(snapshot.feature_values) == 1
        assert snapshot.feature_values[0].feature_name == "age"


class TestModelRegistry:
    """model_registry 테이블 테스트."""

    def test_register_model(self, db_session):
        """모델 등록"""
        model = ModelRegistry(
            version="v1",
            algorithm="LightGBM",
            hyperparameters={"n_estimators": 25},
            features=["age", "income"],
            metrics={"validation_auc": 0.85},
            model_file_path="/model/v1/model.pkl",
            data_count=1000,
            trained_at=datetime.now(timezone.utc),
        )
        db_session.add(model)
        db_session.commit()

        result = db_session.query(ModelRegistry).first()
        assert result.version == "v1"
        assert result.is_active is False

    def test_unique_version(self, db_session):
        """version 유니크 제약조건"""
        m1 = ModelRegistry(
            version="v1", algorithm="LightGBM",
            hyperparameters={}, features=[], metrics={},
            model_file_path="/m1.pkl", data_count=100,
            trained_at=datetime.now(timezone.utc),
        )
        db_session.add(m1)
        db_session.commit()

        m2 = ModelRegistry(
            version="v1", algorithm="LightGBM",
            hyperparameters={}, features=[], metrics={},
            model_file_path="/m2.pkl", data_count=100,
            trained_at=datetime.now(timezone.utc),
        )
        db_session.add(m2)
        with pytest.raises(Exception):
            db_session.commit()

    def test_activate_deactivate(self, db_session):
        """모델 활성화/비활성화"""
        m1 = ModelRegistry(
            version="v1", algorithm="LightGBM",
            hyperparameters={}, features=[], metrics={},
            model_file_path="/m1.pkl", data_count=100,
            is_active=True, status="active",
            trained_at=datetime.now(timezone.utc),
        )
        db_session.add(m1)
        db_session.commit()

        assert m1.is_active is True

        m1.is_active = False
        m1.status = "archived"
        db_session.commit()

        assert m1.is_active is False
        assert m1.status == "archived"


class TestPredictionLog:
    """prediction_logs 테이블 테스트."""

    def test_create_log(self, db_session):
        """예측 이력 생성"""
        log = PredictionLog(
            request_id=str(uuid.uuid4()),
            customer_id="CUST_001",
            accessed_by="test-api-key",
            action_type="predict",
            model_version="v1",
            input_data={"age": 35, "income": 50000},
            probability_of_default=0.15,
            risk_grade="LOW",
            feature_contributions={"age": -0.05},
            response_time_ms=50,
            client_ip="127.0.0.1",
        )
        db_session.add(log)
        db_session.commit()

        result = db_session.query(PredictionLog).first()
        assert result.customer_id == "CUST_001"
        assert result.accessed_by == "test-api-key"
        assert result.probability_of_default == 0.15

    def test_customer_id_nullable(self, db_session):
        """customer_id는 NULL 허용"""
        log = PredictionLog(
            request_id=str(uuid.uuid4()),
            accessed_by="key1",
            model_version="v1",
            input_data={},
            probability_of_default=0.5,
            risk_grade="MEDIUM",
            feature_contributions={},
            response_time_ms=10,
        )
        db_session.add(log)
        db_session.commit()

        assert log.customer_id is None


class TestFeatureChangeLog:
    """feature_change_logs 테이블 테스트."""

    def test_create_change_log(self, db_session):
        """변경 이력 생성"""
        log = FeatureChangeLog(
            feature_name="age",
            change_type="created",
            new_value={"feature_type": "raw", "data_type": "int"},
            changed_by="system",
        )
        db_session.add(log)
        db_session.commit()

        result = db_session.query(FeatureChangeLog).first()
        assert result.feature_name == "age"
        assert result.change_type == "created"
