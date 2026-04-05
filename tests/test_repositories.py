"""
리포지토�� 계층 테스트

SQLite in-memory DB를 사용하여 리포지토리 함수의 CRUD 로직을 검증한다.
"""

import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from scoring.db.models import Base, ModelRegistry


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


class TestFeatureStoreRepository:
    """피처 스토어 리포지토리 테스트."""

    def test_create_feature_definition(self, db_session):
        from scoring.repositories.feature_store import create_feature_definition
        feat = create_feature_definition(
            db_session, "age", "raw", "int",
            description="나이", fss_category="인구통계",
        )
        db_session.commit()
        assert feat.feature_name == "age"
        assert feat.is_active is True

    def test_create_duplicate_returns_existing(self, db_session):
        from scoring.repositories.feature_store import create_feature_definition
        f1 = create_feature_definition(db_session, "age", "raw", "int")
        db_session.commit()
        f2 = create_feature_definition(db_session, "age", "raw", "int")
        assert f1.id == f2.id

    def test_update_feature_creates_change_log(self, db_session):
        from scoring.repositories.feature_store import (
            create_feature_definition,
            get_change_logs,
            update_feature_definition,
        )
        create_feature_definition(db_session, "age", "raw", "int")
        db_session.commit()

        update_feature_definition(
            db_session, "age",
            {"description": "수정된 설명"},
            changed_by="admin",
        )
        db_session.commit()

        logs = get_change_logs(db_session, feature_name="age")
        assert len(logs) >= 2  # created + updated

    def test_deactivate_feature(self, db_session):
        from scoring.repositories.feature_store import (
            create_feature_definition,
            deactivate_feature,
            get_active_features,
        )
        create_feature_definition(db_session, "test_feat", "raw", "int")
        db_session.commit()
        assert len(get_active_features(db_session)) == 1

        deactivate_feature(db_session, "test_feat")
        db_session.commit()
        assert len(get_active_features(db_session)) == 0

    def test_register_default_features(self, db_session):
        from scoring.repositories.feature_store import get_all_features, register_default_features
        register_default_features(db_session)
        features = get_all_features(db_session)
        # 7 raw + 6 derived = 13
        assert len(features) == 13


class TestModelRegistryRepository:
    """모델 레지스트리 리포지토리 테스트."""

    def test_get_next_version_empty_db(self, db_session):
        from scoring.repositories.model_registry import get_next_version
        assert get_next_version(db_session) == "v1"

    def test_get_next_version_with_existing(self, db_session):
        from scoring.repositories.model_registry import get_next_version, register_model
        register_model(
            db_session, "v1", "LightGBM", {}, [], {}, {}, "/m.pkl",
            data_count=100, trained_at=datetime.now(timezone.utc),
        )
        db_session.commit()
        assert get_next_version(db_session) == "v2"

    def test_register_and_activate(self, db_session):
        from scoring.repositories.model_registry import (
            activate_model,
            get_active_model,
            register_model,
        )
        register_model(
            db_session, "v1", "LightGBM", {}, [], {}, {}, "/m.pkl",
            data_count=100, trained_at=datetime.now(timezone.utc),
        )
        db_session.commit()

        activate_model(db_session, "v1")
        db_session.commit()

        active = get_active_model(db_session)
        assert active is not None
        assert active.version == "v1"
        assert active.is_active is True

    def test_activate_switches_previous(self, db_session):
        from scoring.repositories.model_registry import (
            activate_model,
            get_model_by_version,
            register_model,
        )
        register_model(
            db_session, "v1", "LightGBM", {}, [], {}, {}, "/m1.pkl",
            data_count=100, trained_at=datetime.now(timezone.utc),
        )
        activate_model(db_session, "v1")
        db_session.commit()

        register_model(
            db_session, "v2", "LightGBM", {}, [], {}, {}, "/m2.pkl",
            data_count=200, trained_at=datetime.now(timezone.utc),
        )
        activate_model(db_session, "v2")
        db_session.commit()

        v1 = get_model_by_version(db_session, "v1")
        v2 = get_model_by_version(db_session, "v2")
        assert v1.is_active is False
        assert v2.is_active is True

    def test_list_models(self, db_session):
        from scoring.repositories.model_registry import list_models, register_model
        for i in range(3):
            register_model(
                db_session, f"v{i+1}", "LightGBM", {}, [], {}, {}, f"/m{i+1}.pkl",
                data_count=100, trained_at=datetime.now(timezone.utc),
            )
        db_session.commit()
        models = list_models(db_session)
        assert len(models) == 3


class TestPredictionLogRepository:
    """예측 이력 리포지토리 테스트."""

    def test_create_prediction_log(self, db_session):
        from scoring.repositories.prediction_log import create_prediction_log
        log = create_prediction_log(
            db_session,
            customer_id="CUST_001",
            accessed_by="test-key",
            model_version="v1",
            input_data={"age": 35},
            probability_of_default=0.15,
            risk_grade="LOW",
            feature_contributions={"age": -0.05},
            response_time_ms=50,
        )
        db_session.commit()
        assert log.request_id is not None
        assert log.customer_id == "CUST_001"

    def test_get_history_by_customer(self, db_session):
        from scoring.repositories.prediction_log import (
            create_prediction_log,
            get_prediction_history,
        )
        for cust in ["C001", "C001", "C002"]:
            create_prediction_log(
                db_session,
                customer_id=cust,
                accessed_by="key1",
                model_version="v1",
                input_data={},
                probability_of_default=0.1,
                risk_grade="VERY_LOW",
                feature_contributions={},
                response_time_ms=10,
            )
        db_session.commit()

        history = get_prediction_history(db_session, customer_id="C001")
        assert len(history) == 2

    def test_get_history_by_accessed_by(self, db_session):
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
            feature_contributions={}, response_time_ms=20,
        )
        db_session.commit()

        history = get_prediction_history(db_session, accessed_by="admin-key")
        assert len(history) == 1
        assert history[0].accessed_by == "admin-key"

    def test_history_limit_offset(self, db_session):
        from scoring.repositories.prediction_log import (
            create_prediction_log,
            get_prediction_history,
        )
        for i in range(10):
            create_prediction_log(
                db_session, accessed_by="key",
                model_version="v1", input_data={"i": i},
                probability_of_default=0.1, risk_grade="VERY_LOW",
                feature_contributions={}, response_time_ms=10,
            )
        db_session.commit()

        page1 = get_prediction_history(db_session, limit=3, offset=0)
        page2 = get_prediction_history(db_session, limit=3, offset=3)
        assert len(page1) == 3
        assert len(page2) == 3
        assert page1[0].request_id != page2[0].request_id


class TestSnapshotRepository:
    """스냅샷 리포지토리 테스트."""

    def _make_test_df(self):
        np.random.seed(42)
        return pd.DataFrame({
            "age": np.random.randint(18, 70, 100),
            "income": np.random.uniform(20000, 100000, 100),
            "default": np.random.choice([0, 1], 100, p=[0.88, 0.12]),
        })

    def test_create_snapshot(self, db_session):
        from scoring.repositories.snapshot import create_snapshot
        df = self._make_test_df()
        snap = create_snapshot(
            db_session, df, "test_snap", "test",
            feature_list=["age", "income"],
        )
        db_session.commit()
        assert snap.snapshot_name == "test_snap"
        assert snap.row_count == 100
        assert snap.data_hash is not None

    def test_duplicate_hash_reuses_snapshot(self, db_session):
        from scoring.repositories.snapshot import create_snapshot
        df = self._make_test_df()
        s1 = create_snapshot(db_session, df, "snap_1", "test", ["age", "income"])
        db_session.commit()
        s2 = create_snapshot(db_session, df, "snap_2", "test", ["age", "income"])
        assert s1.id == s2.id

    def test_feature_values_saved(self, db_session):
        from scoring.repositories.snapshot import create_snapshot, get_feature_values
        df = self._make_test_df()
        snap = create_snapshot(db_session, df, "snap_fv", "test", ["age", "income"])
        db_session.commit()

        fvs = get_feature_values(db_session, snap.id)
        feature_names = {fv.feature_name for fv in fvs}
        assert "age" in feature_names
        assert "income" in feature_names

    def test_feature_statistics_stored(self, db_session):
        from scoring.repositories.snapshot import create_snapshot
        df = self._make_test_df()
        snap = create_snapshot(db_session, df, "snap_stats", "test", ["age", "income"])
        db_session.commit()

        assert snap.feature_statistics is not None
        assert "age" in snap.feature_statistics

    def test_class_distribution_stored(self, db_session):
        from scoring.repositories.snapshot import create_snapshot
        df = self._make_test_df()
        snap = create_snapshot(db_session, df, "snap_class", "test", ["age", "income"])
        db_session.commit()

        assert snap.class_distribution is not None
        total = sum(snap.class_distribution.values())
        assert total == 100
