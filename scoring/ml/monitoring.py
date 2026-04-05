"""
PSI(Population Stability Index) 계산 유틸리티 모듈

모델 안정성 모니터링을 위한 PSI 계산 함수를 제공한다.
자동 배치 프로세스는 포함하지 않으며, 수동 호출용이다.

PSI 기준값:
    - < 0.10: 안정 (Stable)
    - 0.10 ~ 0.25: 주의 (Warning)
    - >= 0.25: 재구축 검토 (Action Required)
"""

import logging
from typing import Dict, List, Tuple

import numpy as np

from scoring.config import PSI_THRESHOLDS

logger = logging.getLogger(__name__)

# PSI 계산 시 0 방지를 위한 최소값
_PSI_EPSILON = 1e-6

# 기본 빈 수
DEFAULT_NUM_BINS = 10


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    num_bins: int = DEFAULT_NUM_BINS,
) -> float:
    """
    단일 피처에 대한 PSI를 계산한다.

    PSI = SUM((actual_pct - expected_pct) * ln(actual_pct / expected_pct))

    Args:
        expected: 학습 시점 피처 분포 (1D array)
        actual: 현재 입력 데이터 분포 (1D array)
        num_bins: 분할 구간 수

    Returns:
        PSI 값

    Raises:
        ValueError: 입력 배열이 비어있는 경우
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("입력 배열이 비어있습니다")

    # 학습 데이터 기준으로 구간 분할
    breakpoints = np.linspace(
        min(expected.min(), actual.min()),
        max(expected.max(), actual.max()),
        num_bins + 1,
    )

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    # 비율 계산 (0 방지)
    expected_pct = (expected_counts / len(expected)).clip(min=_PSI_EPSILON)
    actual_pct = (actual_counts / len(actual)).clip(min=_PSI_EPSILON)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def calculate_feature_psi(
    expected_data: Dict[str, np.ndarray],
    actual_data: Dict[str, np.ndarray],
    num_bins: int = DEFAULT_NUM_BINS,
) -> Dict[str, Dict]:
    """
    복수 피처에 대한 PSI를 일괄 계산한다.

    Args:
        expected_data: 피처명 -> 학습 시점 분포 배열
        actual_data: 피처명 -> 현재 입력 분포 배열
        num_bins: 분할 구간 수

    Returns:
        피처명 -> {"psi": float, "status": str} dict
    """
    results = {}
    for feature_name in expected_data:
        if feature_name not in actual_data:
            logger.warning("피처 '%s'가 actual_data에 없습니다. 건너뜁니다.", feature_name)
            continue

        psi_value = calculate_psi(
            expected_data[feature_name],
            actual_data[feature_name],
            num_bins=num_bins,
        )
        status = get_psi_status(psi_value)
        results[feature_name] = {
            "psi": round(psi_value, 6),
            "status": status,
        }

        if status != "stable":
            logger.warning(
                "피처 '%s' PSI=%.4f (%s)",
                feature_name, psi_value, status,
            )

    return results


def get_psi_status(psi_value: float) -> str:
    """
    PSI 값에 대한 판정 상태를 반환한다.

    Args:
        psi_value: PSI 값

    Returns:
        "stable", "warning", 또는 "action_required"
    """
    if psi_value < PSI_THRESHOLDS["stable"]:
        return "stable"
    elif psi_value < PSI_THRESHOLDS["warning"]:
        return "warning"
    else:
        return "action_required"


def calculate_psi_from_statistics(
    expected_mean: float,
    expected_std: float,
    actual_values: np.ndarray,
    num_samples: int = 10000,
    num_bins: int = DEFAULT_NUM_BINS,
) -> float:
    """
    저장된 통계(mean, std)와 현재 데이터 간 PSI를 계산한다.

    데이터 스냅샷의 feature_statistics로부터 정규분포를 가정하여
    시뮬레이션된 기대 분포와 비교한다.

    Args:
        expected_mean: 학습 시점 평균
        expected_std: 학습 시점 표준편차
        actual_values: 현재 데이터 배열
        num_samples: 시뮬레이션 샘플 수
        num_bins: 분할 구간 수

    Returns:
        PSI 값
    """
    if expected_std <= 0:
        expected_std = _PSI_EPSILON

    np.random.seed(42)
    simulated_expected = np.random.normal(expected_mean, expected_std, num_samples)
    return calculate_psi(simulated_expected, actual_values, num_bins=num_bins)
