"""
모델 버전관리 서비스 테스트

버전 부여, 활성화, 롤백, clip_bounds 재로드를 검증한다.
"""

import os
import pickle
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from scoring.db.models import Base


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


class _PicklableModel:
    """pickle 직렬화가 가능한 간단한 모의 모델."""
    def predict_proba(self, X):
        return np.array([[0.8, 0.2]])


@pytest.fixture
def mock_model():
    """간단한 모의 모델."""
    return _PicklableModel()


class TestModelVersionService:
    """모델 버전관리 서비스 테스트."""

    def test_register_trained_model(self, db_session, mock_model, tmp_path, monkeypatch):
        """모델 등록 및 버전 부여"""
        import scoring.config as config
        monkeypatch.setattr(config, "MODEL_VERSIONS_DIR", tmp_path / "versions")
        monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "model")
        monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model" / "model.pkl")
        monkeypatch.setattr(config, "METADATA_PATH", tmp_path / "model" / "model_metadata.json")
        monkeypatch.setattr(config, "SNAPSHOTS_DIR", tmp_path / "snapshots")

        from scoring.services.model_version_service import register_trained_model

        metrics = {
            "train_auc": 0.85,
            "validation_auc": 0.80,
            "f1": 0.5,
            "precision": 0.6,
            "recall": 0.4,
            "pr_auc": 0.7,
            "ks_statistic": 35.0,
            "gini_coefficient": 0.6,
            "accuracy_ratio": 0.6,
            "feature_importance": {"age": 0.3},
            "data_count": 100,
            "features": ["age", "income"],
        }

        df = pd.DataFrame({"age": [30, 40], "income": [50000, 60000], "default": [0, 1]})

        version = register_trained_model(
            db=db_session,
            model=mock_model,
            metrics=metrics,
            df=df,
            data_source="test",
            clip_bounds={"age": {"q1": 18, "q99": 70}},
            strict=False,
        )

        assert version == "v1"

        # 모델 파일 확인
        model_file = tmp_path / "versions" / "v1" / "model.pkl"
        assert model_file.exists()

    def test_sequential_version_numbers(self, db_session, mock_model, tmp_path, monkeypatch):
        """연속 학습 시 v1, v2 순서 부여"""
        import scoring.config as config
        monkeypatch.setattr(config, "MODEL_VERSIONS_DIR", tmp_path / "versions")
        monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "model")
        monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model" / "model.pkl")
        monkeypatch.setattr(config, "METADATA_PATH", tmp_path / "model" / "model_metadata.json")
        monkeypatch.setattr(config, "SNAPSHOTS_DIR", tmp_path / "snapshots")

        from scoring.services.model_version_service import register_trained_model

        metrics1 = {
            "train_auc": 0.85, "validation_auc": 0.80, "f1": 0.5,
            "precision": 0.6, "recall": 0.4, "pr_auc": 0.7,
            "feature_importance": {}, "data_count": 100, "features": ["age"],
        }
        metrics2 = {
            "train_auc": 0.87, "validation_auc": 0.82, "f1": 0.55,
            "precision": 0.65, "recall": 0.45, "pr_auc": 0.72,
            "feature_importance": {}, "data_count": 200, "features": ["age"],
        }

        v1 = register_trained_model(db_session, mock_model, metrics1, strict=False)
        v2 = register_trained_model(db_session, mock_model, metrics2, strict=False)

        assert v1 == "v1"
        assert v2 == "v2"

    def test_activate_loads_clip_bounds(self, db_session, mock_model, tmp_path, monkeypatch):
        """롤백 시 clip_bounds 재로드"""
        import scoring.config as config
        monkeypatch.setattr(config, "MODEL_VERSIONS_DIR", tmp_path / "versions")
        monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "model")
        monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model" / "model.pkl")
        monkeypatch.setattr(config, "METADATA_PATH", tmp_path / "model" / "model_metadata.json")
        monkeypatch.setattr(config, "SNAPSHOTS_DIR", tmp_path / "snapshots")

        from scoring.services.model_version_service import (
            activate_model_version,
            register_trained_model,
        )

        clip_v1 = {"age": {"q1": 18, "q99": 65}}
        clip_v2 = {"age": {"q1": 20, "q99": 70}}

        metrics = {
            "train_auc": 0.85, "validation_auc": 0.80, "f1": 0.5,
            "precision": 0.6, "recall": 0.4, "pr_auc": 0.7,
            "feature_importance": {}, "data_count": 100, "features": ["age"],
        }

        register_trained_model(db_session, mock_model, metrics, clip_bounds=clip_v1, strict=False)
        register_trained_model(db_session, mock_model, metrics, clip_bounds=clip_v2, strict=False)

        # v1으로 롤백
        success, msg = activate_model_version(db_session, "v1")
        assert success is True

        from scoring.ml.preprocessor import get_clip_bounds
        bounds = get_clip_bounds()
        assert bounds is not None
        assert bounds["age"]["q1"] == 18
        assert bounds["age"]["q99"] == 65
