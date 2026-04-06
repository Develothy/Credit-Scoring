"""
예측 수행 모듈

학습된 파이프라인(전처리 + 모델)을 로드하고, 단건 입력에 대해
부도 확률(PD), risk_grade, SHAP 기반 피처 기여도를 반환한다.

모델 로드 시:
- SHA-256 해시를 검증하여 무결성을 확인한다.
- SHAP TreeExplainer를 1회 초기화하여 재사용한다.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import shap

from scoring.config import (
    DERIVED_FEATURES,
    FEATURE_COLUMNS,
    RISK_GRADE_THRESHOLDS,
)
from scoring.ml.preprocessor import preprocess, set_clip_bounds

logger = logging.getLogger(__name__)


class ModelIntegrityError(Exception):
    """모델 파일 무결성 검증 실패."""
    pass


class Predictor:
    """
    예측 수행 클래스.

    모델과 SHAP Explainer를 인스턴스 변수로 관리하여
    멀티프로세스 환경에서의 상태 충돌을 방지한다.
    """

    def __init__(self) -> None:
        self.shap_explainer: Optional[shap.TreeExplainer] = None

    def init_explainer(self, model: Any) -> None:
        """SHAP TreeExplainer를 초기화한다."""
        self.shap_explainer = shap.TreeExplainer(model)
        logger.info("SHAP TreeExplainer initialized")

    def compute_shap_contributions(
        self,
        model: Any,
        X: pd.DataFrame,
        feature_cols: list,
    ) -> Dict[str, float]:
        """
        SHAP TreeExplainer를 사용하여 피처 기여도를 계산한다.
        양수는 부도 확률 증가 방향, 음수는 감소 방향을 의미한다.
        """
        if self.shap_explainer is None:
            self.shap_explainer = shap.TreeExplainer(model)

        shap_values = self.shap_explainer.shap_values(X)

        # LightGBM binary의 경우 shap_values는 리스트(2개 클래스)일 수 있음
        if isinstance(shap_values, list):
            values = shap_values[1][0]
        else:
            values = shap_values[0]

        contributions = {}
        for i, col in enumerate(feature_cols):
            contributions[col] = round(float(values[i]), 4)

        return contributions


# ── Predictor 팩토리 ─────────────────────────────────────────
# DI 패턴에서는 ModelContainer.predictor를 사용한다.
# 모듈 함수(load_model, predict)에서 predictor 인자가 None일 때
# 새 Predictor를 생성하여 반환한다 (전역 상태 없음).


def _create_predictor() -> Predictor:
    """새 Predictor 인스턴스를 생성한다."""
    return Predictor()


def _compute_file_hash(path: Path) -> str:
    """파일의 SHA-256 해시를 계산한다. (하위 호환 래퍼)"""
    from scoring.utils import compute_file_hash
    return compute_file_hash(path)


def load_model(path: str, predictor: Optional[Predictor] = None) -> Any:
    """
    pickle로 직렬화된 파이프라인(모델 + 전처리 클리핑 범위)을 로드한다.

    모델 파일의 SHA-256 해시를 메타데이터와 비교하여 무결성을 검증한다.
    해시 미존재(하위 호환) 시 경고 로깅 후 허용한다.

    Args:
        path: model.pkl 파일 경로
        predictor: Predictor 인스턴스 (None이면 모듈 레벨 인스턴스 사용)

    Returns:
        역직렬화된 모델 객체 (LGBMClassifier)

    Raises:
        FileNotFoundError: 모델 파일이 존재하지 않을 경우
        ModelIntegrityError: 해시 불일치 시
    """
    if predictor is None:
        predictor = _create_predictor()

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    # 해시 검증 (메타데이터가 존재하는 경우)
    metadata_path = path.parent / "model_metadata.json"
    if metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            expected_hash = metadata.get("model_hash")
            if expected_hash:
                actual_hash = _compute_file_hash(path)
                if actual_hash != expected_hash:
                    raise ModelIntegrityError(
                        f"Model file integrity check failed: "
                        f"expected={expected_hash[:16]}..., actual={actual_hash[:16]}..."
                    )
                logger.info("Model integrity verified (hash=%s...)", actual_hash[:16])
            else:
                logger.warning("No model_hash in metadata, skipping integrity check")
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Metadata read error during hash verification: %s", e)

    with open(path, "rb") as f:
        obj = pickle.load(f)

    # Pipeline dict 형식 처리
    if isinstance(obj, dict) and "model" in obj:
        model = obj["model"]
        clip_bounds = obj.get("clip_bounds")
        set_clip_bounds(clip_bounds)
        logger.info("Pipeline loaded: %s (clip bounds %s)",
                     path, "restored" if clip_bounds else "none")
    else:
        model = obj
        logger.info("Model loaded (legacy format): %s", path)

    # SHAP TreeExplainer 1회 초기화
    predictor.init_explainer(model)

    return model


def load_metadata(path: str) -> Dict[str, Any]:
    """
    모델 메타데이터 JSON을 로드한다.

    Args:
        path: model_metadata.json 파일 경로

    Returns:
        메타데이터 dict
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    logger.info("Metadata loaded: %s", path)
    return metadata


def predict(
    model: Any,
    input_dict: Dict[str, Any],
    include_explanations: bool = True,
    predictor: Optional[Predictor] = None,
) -> Dict[str, Any]:
    """
    단건 입력에 대해 부도 확률, risk_grade, SHAP 기여도를 반환한다.

    Args:
        model: 학습된 LightGBM 모델
        input_dict: 고객 데이터 dict (customer_id 불포함)
        include_explanations: True이면 전체 피처 기여도를 반환,
            False이면 reason code용 상위 기여도만 계산하고
            feature_contributions는 빈 dict로 반환
        predictor: Predictor 인스턴스 (None이면 모듈 레벨 인스턴스 사용)

    Returns:
        {
            "probability_of_default": float,
            "risk_grade": str,
            "feature_contributions": dict
        }
    """
    if predictor is None:
        predictor = _create_predictor()

    # DataFrame 변환 및 전처리
    df = pd.DataFrame([input_dict])
    df_processed = preprocess(df, is_train=False)

    feature_cols = FEATURE_COLUMNS + DERIVED_FEATURES
    X = df_processed[feature_cols]

    # 부도 확률 예측
    proba = model.predict_proba(X)[0, 1]
    proba = float(np.clip(proba, 0.0, 1.0))

    # risk_grade 산정
    risk_grade = _get_risk_grade(proba)

    # SHAP 기반 피처 기여도 계산
    # reason_codes 생성에 항상 필요하므로 내부적으로는 항상 계산한다.
    all_contributions = _compute_shap_contributions(model, X, feature_cols, predictor)

    result = {
        "probability_of_default": round(proba, 4),
        "risk_grade": risk_grade,
        "feature_contributions": all_contributions if include_explanations else {},
        "_all_contributions": all_contributions,  # reason code 생성용 (항상 포함)
    }

    logger.info("Prediction completed: PD=%.4f, grade=%s", proba, risk_grade)
    return result


def _get_risk_grade(pd_value: float) -> str:
    """PD 값에 따라 risk_grade를 반환한다."""
    for lower, upper, grade in RISK_GRADE_THRESHOLDS:
        if lower <= pd_value < upper:
            return grade
    return "VERY_HIGH"


def _compute_shap_contributions(
    model: Any,
    X: pd.DataFrame,
    feature_cols: list,
    predictor: Optional[Predictor] = None,
) -> Dict[str, float]:
    """SHAP TreeExplainer를 사용하여 피처 기여도를 계산한다."""
    if predictor is None:
        predictor = _create_predictor()
    return predictor.compute_shap_contributions(model, X, feature_cols)
