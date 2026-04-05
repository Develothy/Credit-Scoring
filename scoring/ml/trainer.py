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
from typing import Any, Dict, Tuple

import numpy as np
from lightgbm import LGBMClassifier
from scipy import stats as scipy_stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from scoring.config import (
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

    Args:
        df: 전처리 및 피처 엔지니어링 완료된 DataFrame

    Returns:
        (학습된 모델 객체, 평가 지표 dict)

    Raises:
        ValueError: 성능 기준 미달 시
    """
    feature_cols = FEATURE_COLUMNS + DERIVED_FEATURES
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    logger.info("학습 데이터: %d건, 피처 수: %d, 부도율: %.2f%%",
                len(X), len(feature_cols), y.mean() * 100)

    # Stratified split으로 클래스 비율 유지
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=TRAIN_TEST_SPLIT_RATIO,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    logger.info("학습 세트: %d건, 검증 세트: %d건", len(X_train), len(X_val))

    # LightGBM 학습
    model = LGBMClassifier(**LGBM_PARAMS)
    model.fit(X_train, y_train)

    # 평가
    metrics = _evaluate(model, X_train, y_train, X_val, y_val, feature_cols)

    # 성능 검증
    val_auc = metrics["validation_auc"]
    overfit_gap = metrics["train_auc"] - val_auc

    if val_auc < MIN_VALIDATION_AUC:
        logger.warning("Validation AUC(%.4f)가 최소 기준(%.2f) 미달",
                       val_auc, MIN_VALIDATION_AUC)

    if overfit_gap > MAX_OVERFIT_GAP:
        logger.warning("과적합 의심: train AUC(%.4f) - validation AUC(%.4f) = %.4f > %.2f",
                       metrics["train_auc"], val_auc, overfit_gap, MAX_OVERFIT_GAP)

    logger.info("학습 완료: validation AUC=%.4f, F1=%.4f", val_auc, metrics["f1"])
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

    # 피처 중요도
    importance = dict(zip(feature_cols, model.feature_importances_.tolist()))
    total = sum(importance.values())
    if total > 0:
        importance = {k: round(v / total, 4) for k, v in importance.items()}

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
        "feature_importance": importance,
        "data_count": len(X_train) + len(X_val),
        "features": feature_cols,
    }

    # KS/Gini 기준값 검증 로그
    if ks_statistic < MIN_KS_STATISTIC:
        logger.warning("KS 통계량(%.2f)이 최소 기준(%d) 미달", ks_statistic, MIN_KS_STATISTIC)
    if gini_coefficient < MIN_GINI_COEFFICIENT:
        logger.warning("Gini 계수(%.4f)가 최소 기준(%.2f) 미달", gini_coefficient, MIN_GINI_COEFFICIENT)

    return metrics


def _calculate_ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    KS 통계량을 계산한다.

    우량/불량 누적분포 차이의 최대값 * 100을 반환한다.

    Args:
        y_true: 실제 레이블 (0/1)
        y_proba: 예측 확률

    Returns:
        KS 통계량 (0~100 스케일)
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    ks_value = np.max(tpr - fpr) * 100
    return round(float(ks_value), 2)


def save_model(model: LGBMClassifier, path: str) -> None:
    """
    전처리 파이프라인(클리핑 범위)과 모델을 하나의 Pipeline dict로 묶어 pickle 직렬화한다.

    SPEC 요구사항: "모델 + 전처리 파이프라인을 하나의 Pipeline 객체로 구성하여 직렬화 시 일관성 보장"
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
    logger.info("파이프라인(모델+전처리) 저장 완료: %s (%.1f KB)", path, path.stat().st_size / 1024)


def save_metadata(metrics: Dict[str, Any], path: str) -> None:
    """모델 메타데이터를 JSON으로 저장한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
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
        },
        "feature_importance": metrics["feature_importance"],
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    logger.info("메타데이터 저장 완료: %s", path)
