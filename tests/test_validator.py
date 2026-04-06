"""
모델 검증 모듈 단위 테스트

ModelValidator, ValidationResult의 동작을 검증한다.
"""

import pytest

from scoring.ml.validator import ModelValidator, ValidationResult


@pytest.fixture
def validator():
    return ModelValidator()


@pytest.fixture
def good_metrics():
    """모든 기준을 통과하는 지표."""
    return {
        "validation_auc": 0.85,
        "train_auc": 0.87,
        "ks_statistic": 45.0,
        "gini_coefficient": 0.70,
        "brier_score": 0.15,
    }


@pytest.fixture
def bad_metrics():
    """기준 미달 지표."""
    return {
        "validation_auc": 0.55,
        "train_auc": 0.90,
        "ks_statistic": 10.0,
        "gini_coefficient": 0.10,
        "brier_score": 0.40,
    }


class TestValidationResult:
    """ValidationResult 단위 테스트."""

    def test_default_passed(self):
        """기본 상태는 통과."""
        result = ValidationResult()
        assert result.passed is True
        assert len(result.errors) == 0

    def test_add_error_fails(self):
        """에러 추가 시 passed=False."""
        result = ValidationResult()
        result.add_error("test error")
        assert result.passed is False
        assert len(result.errors) == 1

    def test_add_warning_keeps_passed(self):
        """경고 추가 시 passed 유지."""
        result = ValidationResult()
        result.add_warning("test warning")
        assert result.passed is True
        assert len(result.warnings) == 1


class TestModelValidator:
    """ModelValidator 단위 테스트."""

    def test_good_metrics_pass(self, validator, good_metrics):
        """양호한 지표는 통과."""
        result = validator.validate_model(
            metrics=good_metrics,
            data_count=5000,
            default_count=500,
            strict=True,
        )
        assert result.passed is True
        assert len(result.errors) == 0

    def test_low_auc_fails(self, validator):
        """AUC < 0.7이면 실패."""
        metrics = {"validation_auc": 0.65, "train_auc": 0.67}
        result = validator.validate_model(metrics=metrics, strict=False)
        assert result.passed is False
        assert any("AUC" in e for e in result.errors)

    def test_low_ks_fails(self, validator):
        """KS < 20이면 실패."""
        metrics = {"validation_auc": 0.85, "train_auc": 0.87, "ks_statistic": 15.0}
        result = validator.validate_model(metrics=metrics, strict=False)
        assert result.passed is False
        assert any("KS" in e for e in result.errors)

    def test_low_gini_fails(self, validator):
        """Gini < 0.4이면 실패."""
        metrics = {"validation_auc": 0.85, "train_auc": 0.87, "gini_coefficient": 0.30}
        result = validator.validate_model(metrics=metrics, strict=False)
        assert result.passed is False
        assert any("Gini" in e for e in result.errors)

    def test_high_brier_fails(self, validator):
        """Brier > 0.25이면 실패."""
        metrics = {"validation_auc": 0.85, "train_auc": 0.87, "brier_score": 0.30}
        result = validator.validate_model(metrics=metrics, strict=False)
        assert result.passed is False
        assert any("Brier" in e for e in result.errors)

    def test_overfit_gap_fails(self, validator):
        """|train_auc - val_auc| > 0.10이면 실패."""
        metrics = {"validation_auc": 0.70, "train_auc": 0.85}
        result = validator.validate_model(metrics=metrics, strict=False)
        assert result.passed is False
        assert any("Overfit" in e for e in result.errors)

    def test_data_leakage_warning(self, validator):
        """val_auc - train_auc > 0.05이면 경고."""
        metrics = {"validation_auc": 0.90, "train_auc": 0.83}
        result = validator.validate_model(metrics=metrics, strict=False)
        assert any("leakage" in w.lower() for w in result.warnings)

    def test_insufficient_samples_strict(self, validator, good_metrics):
        """strict 모드에서 샘플 수 부족이면 실패."""
        result = validator.validate_model(
            metrics=good_metrics,
            data_count=500,
            default_count=500,
            strict=True,
        )
        assert result.passed is False
        assert any("samples" in e.lower() for e in result.errors)

    def test_insufficient_defaults_strict(self, validator, good_metrics):
        """strict 모드에서 부도 건수 부족이면 실패."""
        result = validator.validate_model(
            metrics=good_metrics,
            data_count=5000,
            default_count=50,
            strict=True,
        )
        assert result.passed is False
        assert any("default" in e.lower() for e in result.errors)

    def test_insufficient_samples_lenient(self, validator, good_metrics):
        """PoC 모드에서 샘플 수 부족은 경고만."""
        result = validator.validate_model(
            metrics=good_metrics,
            data_count=500,
            default_count=50,
            strict=False,
        )
        assert result.passed is True
        assert len(result.warnings) > 0

    def test_all_bad_metrics(self, validator, bad_metrics):
        """모든 지표 미달 시 복수 에러."""
        result = validator.validate_model(metrics=bad_metrics, strict=False)
        assert result.passed is False
        assert len(result.errors) >= 4  # AUC, KS, Gini, Brier, Overfit

    def test_metrics_summary(self, validator, good_metrics):
        """metrics_summary가 채워지는지 확인."""
        result = validator.validate_model(
            metrics=good_metrics,
            data_count=5000,
            default_count=500,
            strict=True,
        )
        assert "validation_auc" in result.metrics_summary
        assert result.metrics_summary["strict_mode"] is True
