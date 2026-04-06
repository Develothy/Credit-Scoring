"""
독립 모델 검증 모듈

학습 모듈(trainer.py)과 분리된 검증 로직을 제공한다.
금감원 CSS 모범규준 및 바젤 IRB 요구사항에 따라
학습 주체 != 검증 주체의 논리적 분리를 달성한다.

검증 항목:
    1. 판별력: AUC >= 0.7, KS >= 20, Gini >= 0.4
    2. 정확도: Brier Score <= 0.25
    3. 데이터 최소 요건: 샘플 수 >= 2000, 부도 건수 >= 100
    4. 과적합 갭: |train_auc - val_auc| <= 0.10
    5. Data leakage: val_auc - train_auc <= 0.05
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from scoring.config import (
    MAX_OVERFIT_GAP,
    MIN_GINI_COEFFICIENT,
    MIN_KS_STATISTIC,
    MIN_VALIDATION_AUC,
)

logger = logging.getLogger(__name__)

# 모델 검증 상수 (config에서 가져오되, 기본값 제공)
try:
    from scoring.config import (
        DATA_LEAKAGE_GAP,
        MAX_BRIER_SCORE,
        MIN_DEFAULT_EVENTS,
        MIN_TRAINING_SAMPLES,
    )
except ImportError:
    MIN_TRAINING_SAMPLES = 2000
    MIN_DEFAULT_EVENTS = 100
    MAX_BRIER_SCORE = 0.25
    DATA_LEAKAGE_GAP = 0.05


@dataclass
class ValidationResult:
    """모델 검증 결과를 구조화된 객체로 반환한다."""

    passed: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics_summary: Dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        """검증 실패 항목을 추가한다."""
        self.errors.append(message)
        self.passed = False

    def add_warning(self, message: str) -> None:
        """검증 경고 항목을 추가한다."""
        self.warnings.append(message)


class ModelValidator:
    """
    독립 모델 검증기.

    학습 모듈과 분리되어 판별력, 정확도, 데이터 요건을 종합 검증한다.
    """

    def validate_model(
        self,
        metrics: Dict[str, Any],
        data_count: Optional[int] = None,
        default_count: Optional[int] = None,
        strict: bool = True,
    ) -> ValidationResult:
        """
        모델 검증을 수행한다.

        Args:
            metrics: 학습 결과 평가 지표 dict
            data_count: 전체 학습 데이터 건수
            default_count: 부도 이벤트 건수
            strict: True이면 프로덕션 기준 적용, False이면 PoC 모드

        Returns:
            ValidationResult 객체
        """
        result = ValidationResult()

        # 1. 판별력 검증
        self._validate_discrimination(metrics, result)

        # 2. Calibration 검증 (Brier Score)
        self._validate_calibration(metrics, result)

        # 3. 과적합/Data leakage 검증
        self._validate_overfit(metrics, result)

        # 4. 데이터 최소 요건 (strict 모드에서만 강제)
        if strict:
            self._validate_data_requirements(data_count, default_count, result)
        else:
            self._validate_data_requirements_lenient(data_count, default_count, result)

        # metrics 요약
        result.metrics_summary = {
            "validation_auc": metrics.get("validation_auc"),
            "ks_statistic": metrics.get("ks_statistic"),
            "gini_coefficient": metrics.get("gini_coefficient"),
            "brier_score": metrics.get("brier_score"),
            "train_auc": metrics.get("train_auc"),
            "data_count": data_count,
            "default_count": default_count,
            "strict_mode": strict,
        }

        if result.passed:
            logger.info("Model validation PASSED: %s", result.metrics_summary)
        else:
            logger.warning(
                "Model validation FAILED: errors=%s, metrics=%s",
                result.errors, result.metrics_summary,
            )

        return result

    def _validate_discrimination(self, metrics: Dict[str, Any], result: ValidationResult) -> None:
        """판별력 지표를 검증한다."""
        val_auc = metrics.get("validation_auc")
        if val_auc is not None and val_auc < MIN_VALIDATION_AUC:
            result.add_error(
                f"Validation AUC({val_auc:.4f}) < minimum({MIN_VALIDATION_AUC})"
            )

        ks = metrics.get("ks_statistic")
        if ks is not None and ks < MIN_KS_STATISTIC:
            result.add_error(
                f"KS statistic({ks:.2f}) < minimum({MIN_KS_STATISTIC})"
            )

        gini = metrics.get("gini_coefficient")
        if gini is not None and gini < MIN_GINI_COEFFICIENT:
            result.add_error(
                f"Gini coefficient({gini:.4f}) < minimum({MIN_GINI_COEFFICIENT})"
            )

    def _validate_calibration(self, metrics: Dict[str, Any], result: ValidationResult) -> None:
        """Calibration (Brier Score)을 검증한다."""
        brier = metrics.get("brier_score")
        if brier is not None and brier > MAX_BRIER_SCORE:
            result.add_error(
                f"Brier Score({brier:.4f}) > maximum({MAX_BRIER_SCORE})"
            )

    def _validate_overfit(self, metrics: Dict[str, Any], result: ValidationResult) -> None:
        """과적합 갭과 data leakage를 검증한다."""
        train_auc = metrics.get("train_auc")
        val_auc = metrics.get("validation_auc")

        if train_auc is not None and val_auc is not None:
            gap = abs(train_auc - val_auc)
            if gap > MAX_OVERFIT_GAP:
                result.add_error(
                    f"Overfit gap(|{train_auc:.4f} - {val_auc:.4f}| = {gap:.4f}) "
                    f"> maximum({MAX_OVERFIT_GAP})"
                )

            # Data leakage 경고
            leakage_gap = val_auc - train_auc
            if leakage_gap > DATA_LEAKAGE_GAP:
                result.add_warning(
                    f"Potential data leakage: val_auc({val_auc:.4f}) - "
                    f"train_auc({train_auc:.4f}) = {leakage_gap:.4f} > {DATA_LEAKAGE_GAP}"
                )

    def _validate_data_requirements(
        self,
        data_count: Optional[int],
        default_count: Optional[int],
        result: ValidationResult,
    ) -> None:
        """프로덕션 데이터 최소 요건을 검증한다."""
        if data_count is not None and data_count < MIN_TRAINING_SAMPLES:
            result.add_error(
                f"Training samples({data_count}) < minimum({MIN_TRAINING_SAMPLES})"
            )

        if default_count is not None and default_count < MIN_DEFAULT_EVENTS:
            result.add_error(
                f"Default events({default_count}) < minimum({MIN_DEFAULT_EVENTS})"
            )

    def _validate_data_requirements_lenient(
        self,
        data_count: Optional[int],
        default_count: Optional[int],
        result: ValidationResult,
    ) -> None:
        """PoC 모드에서 데이터 요건을 경고로만 처리한다."""
        if data_count is not None and data_count < MIN_TRAINING_SAMPLES:
            result.add_warning(
                f"Training samples({data_count}) < recommended({MIN_TRAINING_SAMPLES}) "
                f"[PoC mode: not enforced]"
            )

        if default_count is not None and default_count < MIN_DEFAULT_EVENTS:
            result.add_warning(
                f"Default events({default_count}) < recommended({MIN_DEFAULT_EVENTS}) "
                f"[PoC mode: not enforced]"
            )
