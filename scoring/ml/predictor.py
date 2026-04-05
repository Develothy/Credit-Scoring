"""
예측 수행 모듈

학습된 파이프라인(전처리 + 모델)을 로드하고, 단건 입력에 대해
부도 확률(PD), risk_grade, SHAP 기반 피처 기여도를 반환한다.

모델 로드 시 SHAP TreeExplainer를 1회 초기화하여 재사용한다.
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
        logger.info("SHAP TreeExplainer 초기화 완료")

    def compute_shap_contributions(
        self,
        model: Any,
        X: pd.DataFrame,
        feature_cols: list,
    ) -> Dict[str, float]:
        """
        SHAP TreeExplainer를 사용하여 피처 기여도를 계산한다.
        양수는 부도 확률 증가 방향, 음수는 감소 방향을 의미한다.

        모델 로드 시 초기화된 Explainer를 재사용하여 성능을 최적화한다.
        """
        # 캐시된 Explainer가 없는 경우 (테스트 등에서 load_model 없이 직접 호출)
        if self.shap_explainer is None:
            self.shap_explainer = shap.TreeExplainer(model)

        shap_values = self.shap_explainer.shap_values(X)

        # LightGBM binary의 경우 shap_values는 리스트(2개 클래스)일 수 있음
        if isinstance(shap_values, list):
            # class 1 (default) 의 SHAP 값 사용
            values = shap_values[1][0]
        else:
            values = shap_values[0]

        contributions = {}
        for i, col in enumerate(feature_cols):
            contributions[col] = round(float(values[i]), 4)

        return contributions


# ── 기본 인스턴스 (하위 호환) ──────────────────────────────────
_default_predictor = Predictor()


def load_model(path: str) -> Any:
    """
    pickle로 직렬화된 파이프라인(모델 + 전처리 클리핑 범위)을 로드한다.

    Pipeline dict 형식인 경우 클리핑 범위를 preprocessor 모듈에 복원하고,
    SHAP TreeExplainer를 1회 초기화한다.
    하위 호환을 위해 단독 모델 객체도 지원한다.

    Args:
        path: model.pkl 파일 경로

    Returns:
        역직렬화된 모델 객체 (LGBMClassifier)

    Raises:
        FileNotFoundError: 모델 파일이 존재하지 않을 경우
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {path}")

    with open(path, "rb") as f:
        obj = pickle.load(f)

    # Pipeline dict 형식 처리
    if isinstance(obj, dict) and "model" in obj:
        model = obj["model"]
        clip_bounds = obj.get("clip_bounds")
        set_clip_bounds(clip_bounds)
        logger.info("파이프라인 로드 완료: %s (클리핑 범위 %s)",
                     path, "복원됨" if clip_bounds else "없음")
    else:
        # 하위 호환: 단독 모델 객체
        model = obj
        logger.info("모델 로드 완료 (레거시 형식): %s", path)

    # SHAP TreeExplainer 1회 초기화
    _default_predictor.init_explainer(model)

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
        raise FileNotFoundError(f"메타데이터 파일을 찾을 수 없습니다: {path}")

    with open(path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    logger.info("메타데이터 로드 완료: %s", path)
    return metadata


def predict(model: Any, input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    단건 입력에 대해 부도 확률, risk_grade, SHAP 기여도를 반환한다.

    Args:
        model: 학습된 LightGBM 모델
        input_dict: 고객 데이터 dict (customer_id 불포함)

    Returns:
        {
            "probability_of_default": float,
            "risk_grade": str,
            "feature_contributions": dict
        }
    """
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
    feature_contributions = _compute_shap_contributions(model, X, feature_cols)

    result = {
        "probability_of_default": round(proba, 4),
        "risk_grade": risk_grade,
        "feature_contributions": feature_contributions,
    }

    logger.info("예측 완료: PD=%.4f, grade=%s", proba, risk_grade)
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
) -> Dict[str, float]:
    """
    SHAP TreeExplainer를 사용하여 피처 기여도를 계산한다.
    양수는 부도 확률 증가 방향, 음수는 감소 방향을 의미한다.

    모델 로드 시 초기화된 Explainer를 재사용하여 성능을 최적화한다.
    """
    return _default_predictor.compute_shap_contributions(model, X, feature_cols)
