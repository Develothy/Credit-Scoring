"""
모델 학습 및 평가 모듈

전처리된 데이터를 학습/검증 세트로 분리하고,
LightGBM 분류 모델을 학습한 뒤 다양한 지표로 성능을 평가한다.
"""

import json
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from lightgbm import LGBMClassifier
from scipy import stats as scipy_stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from scoring.config import (
    DATA_LEAKAGE_GAP,
    DERIVED_FEATURES,
    FEATURE_COLUMNS,
    LGBM_PARAMS,
    MAX_OVERFIT_GAP,
    MIN_GINI_COEFFICIENT,
    MIN_KS_STATISTIC,
    MIN_VALIDATION_AUC,
    RANDOM_SEED,
    TARGET_COLUMN,
    TRAIN_TEST_SPLIT_RATIO,
)

logger = logging.getLogger(__name__)


def train(df: "pd.DataFrame") -> Tuple[LGBMClassifier, Dict[str, Any]]:
    """
    전처리된 DataFrame으로 LightGBM 모델을 학습하고 평가한다.

    학습 결과의 성능 검증은 별도 validator 모듈에서 수행한다.
    이 함수는 모델과 원시 metrics만 반환한다.

    Args:
        df: 전처리 및 피처 엔지니어링 완료된 DataFrame

    Returns:
        (학습된 모델 객체, 평가 지표 dict)
    """
    feature_cols = FEATURE_COLUMNS + DERIVED_FEATURES
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    logger.info("Training data: %d rows, %d features, default rate: %.2f%%",
                len(X), len(feature_cols), y.mean() * 100)

    # Stratified split으로 클래스 비율 유지
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=TRAIN_TEST_SPLIT_RATIO,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    logger.info("Train set: %d rows, Validation set: %d rows", len(X_train), len(X_val))

    # LightGBM 학습
    model = LGBMClassifier(**LGBM_PARAMS)
    model.fit(X_train, y_train)

    # 평가
    metrics = _evaluate(model, X_train, y_train, X_val, y_val, feature_cols)

    # 성능 로깅 (검증은 validator에서 수행)
    val_auc = metrics["validation_auc"]
    overfit_gap = abs(metrics["train_auc"] - val_auc)

    if val_auc < MIN_VALIDATION_AUC:
        logger.warning("Validation AUC(%.4f) below minimum(%.2f)",
                       val_auc, MIN_VALIDATION_AUC)

    if overfit_gap > MAX_OVERFIT_GAP:
        logger.warning("Overfit gap: |train AUC(%.4f) - validation AUC(%.4f)| = %.4f > %.2f",
                       metrics["train_auc"], val_auc, overfit_gap, MAX_OVERFIT_GAP)

    # Data leakage 경고
    leakage_gap = val_auc - metrics["train_auc"]
    if leakage_gap > DATA_LEAKAGE_GAP:
        logger.warning("Potential data leakage: val_auc(%.4f) - train_auc(%.4f) = %.4f > %.2f",
                       val_auc, metrics["train_auc"], leakage_gap, DATA_LEAKAGE_GAP)

    logger.info("Training completed: validation AUC=%.4f, F1=%.4f, Brier=%.4f",
                val_auc, metrics["f1"], metrics.get("brier_score", 0))
    return model, metrics


def _evaluate(
    model: LGBMClassifier,
    X_train: "pd.DataFrame",
    y_train: "pd.Series",
    X_val: "pd.DataFrame",
    y_val: "pd.Series",
    feature_cols: list,
) -> Dict[str, Any]:
    """모델 성능을 평가하여 지표 dict를 반환한다."""
    train_proba = model.predict_proba(X_train)[:, 1]
    val_proba = model.predict_proba(X_val)[:, 1]
    val_pred = model.predict(X_val)

    train_auc = roc_auc_score(y_train, train_proba)
    val_auc = roc_auc_score(y_val, val_proba)

    # KS 통계량 계산 (우량/불량 누적분포 최대 차이 * 100)
    ks_statistic = _calculate_ks_statistic(y_val, val_proba)

    # Gini 계수 및 AR (= 2 * AUC - 1)
    gini_coefficient = round(2 * val_auc - 1, 4)
    accuracy_ratio = gini_coefficient  # Gini와 동일

    # Brier Score (calibration 검증)
    brier = round(float(brier_score_loss(y_val, val_proba)), 4)

    # 피처 중요도
    importance = dict(zip(feature_cols, model.feature_importances_.tolist()))
    total = sum(importance.values())
    if total > 0:
        importance = {k: round(v / total, 4) for k, v in importance.items()}

    # 부도 건수 계산
    default_count = int(y_train.sum() + y_val.sum())

    metrics = {
        "train_auc": round(train_auc, 4),
        "validation_auc": round(val_auc, 4),
        "accuracy": round(accuracy_score(y_val, val_pred), 4),
        "precision": round(precision_score(y_val, val_pred, zero_division=0), 4),
        "recall": round(recall_score(y_val, val_pred, zero_division=0), 4),
        "f1": round(f1_score(y_val, val_pred, zero_division=0), 4),
        "pr_auc": round(average_precision_score(y_val, val_proba), 4),
        "ks_statistic": ks_statistic,
        "gini_coefficient": gini_coefficient,
        "accuracy_ratio": accuracy_ratio,
        "brier_score": brier,
        "feature_importance": importance,
        "data_count": len(X_train) + len(X_val),
        "default_count": default_count,
        "features": feature_cols,
    }

    # KS/Gini 기준값 검증 로그
    if ks_statistic < MIN_KS_STATISTIC:
        logger.warning("KS statistic(%.2f) below minimum(%d)", ks_statistic, MIN_KS_STATISTIC)
    if gini_coefficient < MIN_GINI_COEFFICIENT:
        logger.warning("Gini coefficient(%.4f) below minimum(%.2f)", gini_coefficient, MIN_GINI_COEFFICIENT)

    return metrics


def _calculate_ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    KS 통계량을 계산한다.

    우량/불량 누적분포 차이의 최대값 * 100을 반환한다.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    ks_value = np.max(tpr - fpr) * 100
    return round(float(ks_value), 2)


def save_model(model: LGBMClassifier, path: str) -> str:
    """
    전처리 파이프라인(클리핑 범위)과 모델을 하나의 Pipeline dict로 묶어 pickle 직렬화한다.

    Returns:
        모델 파일의 SHA-256 해시
    """
    from scoring.ml.preprocessor import get_clip_bounds

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pipeline = {
        "model": model,
        "clip_bounds": get_clip_bounds(),
    }

    with open(path, "wb") as f:
        pickle.dump(pipeline, f)

    # SHA-256 해시 계산
    from scoring.utils import compute_file_hash
    model_hash = compute_file_hash(path)

    logger.info("Pipeline saved: %s (%.1f KB, hash=%s...)",
                path, path.stat().st_size / 1024, model_hash[:16])
    return model_hash


def save_metadata(
    metrics: Dict[str, Any],
    path: str,
    version: Optional[str] = None,
    model_hash: Optional[str] = None,
) -> None:
    """
    모델 메타데이터를 JSON으로 저장한다.

    Args:
        metrics: 평가 지표 dict
        path: 저장 경로
        version: 모델 버전. None이면 타임스탬프 기반 자동 생성.
        model_hash: 모델 파일 SHA-256 해시
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # version이 None이면 타임스탬프 기반 자동 생성
    if version is None:
        version = f"v_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    metadata = {
        "version": version,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "data_count": metrics["data_count"],
        "algorithm": "LightGBM",
        "hyperparameters": {
            k: v for k, v in LGBM_PARAMS.items() if k != "verbose"
        },
        "features": metrics["features"],
        "metrics": {
            "train_auc": metrics["train_auc"],
            "validation_auc": metrics["validation_auc"],
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "pr_auc": metrics["pr_auc"],
            "ks_statistic": metrics.get("ks_statistic"),
            "gini_coefficient": metrics.get("gini_coefficient"),
            "accuracy_ratio": metrics.get("accuracy_ratio"),
            "brier_score": metrics.get("brier_score"),
        },
        "feature_importance": metrics["feature_importance"],
    }

    if model_hash:
        metadata["model_hash"] = model_hash

    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    logger.info("Metadata saved: %s (version=%s)", path, version)


def _compute_file_hash(path: Path) -> str:
    """파일의 SHA-256 해시를 계산한다. (하위 호환 래퍼)"""
    from scoring.utils import compute_file_hash
    return compute_file_hash(path)
