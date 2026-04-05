"""
학습/평가 모듈 단위 테스트

모델 학습 완료, AUC 계산 정확성, 시드 재현성, 메타데이터 저장을 검증한다.
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from scoring.config import (
    DERIVED_FEATURES,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    TARGET_COLUMN,
    TRAIN_DATA_PATH,
)
from scoring.ml.data_generator import generate_training_data
from scoring.ml.data_loader import load_data
from scoring.ml.preprocessor import preprocess
from scoring.ml.trainer import save_metadata, save_model, train


@pytest.fixture(scope="module")
def training_data():
    """학습용 전처리 완료 데이터를 제공한다."""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        tmp_path = f.name
    try:
        generate_training_data(tmp_path)
        df = load_data(tmp_path)
        df_processed = preprocess(df, is_train=True)
        return df_processed
    finally:
        os.unlink(tmp_path)


@pytest.fixture(scope="module")
def trained_model(training_data):
    """학습된 모델과 메트릭을 제공한다."""
    model, metrics = train(training_data)
    return model, metrics


class TestModelTraining:
    """모델 학습 테스트"""

    def test_model_is_trained(self, trained_model):
        """모델이 정상적으로 학습되어야 한다"""
        model, _ = trained_model
        assert model is not None
        assert hasattr(model, "predict_proba")

    def test_validation_auc_threshold(self, trained_model):
        """Validation AUC >= 0.7"""
        _, metrics = trained_model
        assert metrics["validation_auc"] >= 0.7, (
            f"Validation AUC {metrics['validation_auc']} < 0.7"
        )

    def test_overfit_gap(self, trained_model):
        """train AUC - validation AUC <= 0.10"""
        _, metrics = trained_model
        gap = metrics["train_auc"] - metrics["validation_auc"]
        assert gap <= 0.10, f"과적합 갭 {gap} > 0.10"

    def test_metrics_completeness(self, trained_model):
        """모든 필수 평가 지표가 포함되어야 한다"""
        _, metrics = trained_model
        required_keys = [
            "train_auc", "validation_auc", "accuracy",
            "precision", "recall", "f1", "pr_auc",
            "feature_importance", "data_count", "features",
        ]
        for key in required_keys:
            assert key in metrics, f"필수 지표 '{key}' 누락"

    def test_feature_importance_keys(self, trained_model):
        """피처 중요도에 모든 피처가 포함되어야 한다"""
        _, metrics = trained_model
        expected_features = FEATURE_COLUMNS + DERIVED_FEATURES
        for feat in expected_features:
            assert feat in metrics["feature_importance"], f"피처 중요도에 '{feat}' 누락"


class TestReproducibility:
    """시드 재현성 테스트"""

    def test_same_seed_same_result(self):
        """동일 시드로 두 번 학습 시 동일 결과가 나와야 한다"""
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            tmp_path = f.name
        try:
            generate_training_data(tmp_path)
            df = load_data(tmp_path)
            df_processed = preprocess(df, is_train=True)

            _, metrics1 = train(df_processed)
            _, metrics2 = train(df_processed)

            assert metrics1["validation_auc"] == metrics2["validation_auc"]
            assert metrics1["f1"] == metrics2["f1"]
        finally:
            os.unlink(tmp_path)


class TestModelSerialization:
    """모델 직렬화 테스트"""

    def test_save_and_load_model(self, trained_model):
        """모델 저장 후 로드가 정상적이어야 한다 (Pipeline 형식)"""
        model, _ = trained_model
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
        try:
            save_model(model, tmp_path)
            assert os.path.exists(tmp_path)
            assert os.path.getsize(tmp_path) > 0

            # Pipeline 형식으로 저장되었는지 확인
            import pickle
            with open(tmp_path, "rb") as f:
                pipeline = pickle.load(f)
            assert isinstance(pipeline, dict)
            assert "model" in pipeline
            assert "clip_bounds" in pipeline
            assert pipeline["clip_bounds"] is not None
            assert hasattr(pipeline["model"], "predict_proba")
        finally:
            os.unlink(tmp_path)

    def test_save_metadata_valid_json(self, trained_model):
        """메타데이터가 유효한 JSON이어야 한다"""
        _, metrics = trained_model
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            tmp_path = f.name
        try:
            save_metadata(metrics, tmp_path)
            with open(tmp_path, "r") as f:
                metadata = json.load(f)

            required_fields = [
                "trained_at", "data_count", "algorithm",
                "hyperparameters", "features", "metrics", "feature_importance",
            ]
            for field in required_fields:
                assert field in metadata, f"메타데이터 필수 필드 '{field}' 누락"

            assert metadata["algorithm"] == "LightGBM"
            assert isinstance(metadata["features"], list)
            assert len(metadata["features"]) > 0
        finally:
            os.unlink(tmp_path)
