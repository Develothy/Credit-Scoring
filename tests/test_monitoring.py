"""
PSI 모니터링 유틸리티 테스트

PSI 계산 정확성, 기준값 판정 로직을 검증한다.
"""

import numpy as np
import pytest

from scoring.ml.monitoring import (
    calculate_feature_psi,
    calculate_psi,
    calculate_psi_from_statistics,
    get_psi_status,
)


class TestPSICalculation:
    """PSI 계산 테스트."""

    def test_identical_distributions_zero_psi(self):
        """동일 분포의 PSI는 0에 가까워야 한다"""
        np.random.seed(42)
        data = np.random.normal(50, 10, 10000)
        psi = calculate_psi(data, data)
        assert psi < 0.01

    def test_similar_distributions_low_psi(self):
        """유사 분포의 PSI는 낮아야 한다 (< 0.10)"""
        np.random.seed(42)
        expected = np.random.normal(50, 10, 10000)
        actual = np.random.normal(51, 10, 10000)
        psi = calculate_psi(expected, actual)
        assert psi < 0.10

    def test_different_distributions_high_psi(self):
        """상이한 분포의 PSI는 높아야 한다 (>= 0.25)"""
        np.random.seed(42)
        expected = np.random.normal(50, 10, 10000)
        actual = np.random.normal(80, 10, 10000)
        psi = calculate_psi(expected, actual)
        assert psi >= 0.25

    def test_psi_always_non_negative(self):
        """PSI는 항상 0 이상이어야 한다"""
        np.random.seed(42)
        for _ in range(10):
            expected = np.random.normal(0, 1, 1000)
            actual = np.random.normal(np.random.uniform(-2, 2), 1, 1000)
            psi = calculate_psi(expected, actual)
            assert psi >= 0

    def test_empty_array_raises(self):
        """빈 배열 입력 시 ValueError"""
        with pytest.raises(ValueError, match="비어있습니다"):
            calculate_psi(np.array([]), np.array([1, 2, 3]))

    def test_custom_num_bins(self):
        """커스텀 빈 수 설정"""
        np.random.seed(42)
        data = np.random.normal(50, 10, 1000)
        psi_5 = calculate_psi(data, data, num_bins=5)
        psi_20 = calculate_psi(data, data, num_bins=20)
        # 동일 분포는 빈 수와 관계없이 낮은 PSI
        assert psi_5 < 0.05
        assert psi_20 < 0.05


class TestPSIStatus:
    """PSI 판정 상태 테스트."""

    def test_stable(self):
        assert get_psi_status(0.05) == "stable"
        assert get_psi_status(0.0) == "stable"
        assert get_psi_status(0.099) == "stable"

    def test_warning(self):
        assert get_psi_status(0.10) == "warning"
        assert get_psi_status(0.15) == "warning"
        assert get_psi_status(0.249) == "warning"

    def test_action_required(self):
        assert get_psi_status(0.25) == "action_required"
        assert get_psi_status(1.0) == "action_required"


class TestFeaturePSI:
    """복수 피처 PSI 계산 테스트."""

    def test_multiple_features(self):
        np.random.seed(42)
        expected = {
            "age": np.random.normal(40, 10, 5000),
            "income": np.random.lognormal(10, 1, 5000),
        }
        actual = {
            "age": np.random.normal(42, 10, 5000),
            "income": np.random.lognormal(10, 1, 5000),
        }

        results = calculate_feature_psi(expected, actual)
        assert "age" in results
        assert "income" in results
        assert "psi" in results["age"]
        assert "status" in results["age"]

    def test_missing_feature_skipped(self):
        np.random.seed(42)
        expected = {"age": np.random.normal(40, 10, 1000), "extra": np.random.normal(0, 1, 1000)}
        actual = {"age": np.random.normal(40, 10, 1000)}

        results = calculate_feature_psi(expected, actual)
        assert "age" in results
        assert "extra" not in results


class TestPSIFromStatistics:
    """통계 기반 PSI 계산 테스트."""

    def test_similar_distribution(self):
        np.random.seed(42)
        actual = np.random.normal(50, 10, 5000)
        psi = calculate_psi_from_statistics(50, 10, actual)
        assert psi < 0.10

    def test_shifted_distribution(self):
        np.random.seed(42)
        actual = np.random.normal(70, 10, 5000)
        psi = calculate_psi_from_statistics(50, 10, actual)
        assert psi > 0.10
