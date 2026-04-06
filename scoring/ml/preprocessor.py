"""
전처리 및 피처 엔지니어링 모듈

원시 데이터를 모델 학습/추론에 적합한 형태로 변환한다.
금감원 CSS 기준을 반영하여 실무에 근접한 파생 피처를 생성한다.
모든 파생 피처에 대해 ZeroDivision 방어 로직을 적용한다.

학습 시 계산한 클리핑 범위(q1/q99)를 저장하여 추론 시 동일하게 적용한다.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    전처리 및 피처 엔지니어링을 수행하는 클래스.

    클리핑 범위(_clip_bounds)를 인스턴스 변수로 관리하여
    멀티프로세스 환경에서의 상태 충돌을 방지한다.
    """

    def __init__(self) -> None:
        self.clip_bounds: Optional[Dict[str, Dict[str, float]]] = None

    def get_clip_bounds(self) -> Optional[Dict[str, Dict[str, float]]]:
        """현재 저장된 클리핑 범위를 반환한다."""
        return self.clip_bounds

    def set_clip_bounds(self, bounds: Optional[Dict[str, Dict[str, float]]]) -> None:
        """클리핑 범위를 설정한다 (Pipeline 로드 시 사용)."""
        self.clip_bounds = bounds

    def preprocess(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """
        원시 DataFrame에 전처리 및 피처 엔지니어링을 수행한다.

        학습 시에는 클리핑 범위(q1/q99)를 계산하여 저장하고,
        추론 시에는 저장된 클리핑 범위를 동일하게 적용한다.

        Args:
            df: 원시 DataFrame (customer_id 제거 후)
            is_train: True이면 학습 모드 (target 컬럼 포함), False이면 추론 모드

        Returns:
            피처 엔지니어링 완료된 DataFrame
        """
        logger.info("전처리 시작 (is_train=%s, rows=%d)", is_train, len(df))

        result = df.copy()

        # 결측치 처리: 수치형 컬럼의 결측치를 중앙값으로 대체
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if result[col].isnull().any():
                median_val = result[col].median()
                result[col] = result[col].fillna(median_val)
                logger.warning("컬럼 '%s'의 결측치 %d건을 중앙값(%s)으로 대체",
                               col, df[col].isnull().sum(), median_val)

        # 파생 피처 생성
        result = _create_derived_features(result)

        # 이상치 처리: 학습 시 q1/q99 범위를 계산하여 저장, 추론 시 동일 범위 적용
        result = self._clip_outliers(result, is_train=is_train)

        # NaN/Inf 최종 방어
        result = result.replace([np.inf, -np.inf], np.nan)
        if result.isnull().any().any():
            logger.warning("NaN 발견, 0으로 대체합니다.")
            result = result.fillna(0)

        logger.info("전처리 완료: 컬럼=%s", list(result.columns))
        return result

    def _clip_outliers(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """
        이상치를 클리핑한다.

        학습 시에는 각 컬럼의 q1(1%)/q99(99%) 범위를 계산하여 인스턴스에 저장하고,
        추론 시에는 학습 시 저장된 범위를 동일하게 적용하여 학습/추론 일관성을 보장한다.
        """
        result = df.copy()
        numeric_cols = result.select_dtypes(include=[np.number]).columns

        # target 컬럼은 클리핑 제외
        cols_to_clip = [c for c in numeric_cols if c != "default"]

        if is_train:
            # 학습 시: 클리핑 범위를 계산하여 저장
            self.clip_bounds = {}
            for col in cols_to_clip:
                q1 = float(result[col].quantile(0.01))
                q99 = float(result[col].quantile(0.99))
                self.clip_bounds[col] = {"q1": q1, "q99": q99}
                result[col] = result[col].clip(lower=q1, upper=q99)
            logger.info("학습 데이터 기준 클리핑 범위 계산 완료 (%d개 컬럼)", len(self.clip_bounds))
        else:
            # 추론 시: 저장된 클리핑 범위 적용
            if self.clip_bounds is not None:
                for col in cols_to_clip:
                    if col in self.clip_bounds:
                        bounds = self.clip_bounds[col]
                        result[col] = result[col].clip(lower=bounds["q1"], upper=bounds["q99"])
                logger.info("저장된 클리핑 범위 적용 완료")
            else:
                logger.warning("저장된 클리핑 범위가 없습니다. 클리핑을 건너뜁니다.")

        return result


# ── 모듈 함수용 Preprocessor 관리 ────────────────────────────
# DI 패턴에서는 ModelContainer에서 Preprocessor를 관리한다.
# 모듈 함수는 하위 호환을 위해 유지하되, 전역 싱글톤 대신
# 지연 초기화 방식을 사용한다.
_lazy_preprocessor: Optional[Preprocessor] = None


def _get_preprocessor() -> Preprocessor:
    """모듈 함수용 Preprocessor를 지연 생성한다."""
    global _lazy_preprocessor
    if _lazy_preprocessor is None:
        _lazy_preprocessor = Preprocessor()
    return _lazy_preprocessor


def get_clip_bounds() -> Optional[Dict[str, Dict[str, float]]]:
    """현재 저장된 클리핑 범위를 반환한다."""
    return _get_preprocessor().get_clip_bounds()


def set_clip_bounds(bounds: Optional[Dict[str, Dict[str, float]]]) -> None:
    """클리핑 범위를 설정한다 (Pipeline 로드 시 사용)."""
    _get_preprocessor().set_clip_bounds(bounds)


def preprocess(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    원시 DataFrame에 전처리 및 피처 엔지니어링을 수행한다.

    학습 시에는 클리핑 범위(q1/q99)를 계산하여 저장하고,
    추론 시에는 저장된 클리핑 범위를 동일하게 적용한다.

    Args:
        df: 원시 DataFrame (customer_id 제거 후)
        is_train: True이면 학습 모드 (target 컬럼 포함), False이면 추론 모드

    Returns:
        피처 엔지니어링 완료된 DataFrame
    """
    return _get_preprocessor().preprocess(df, is_train=is_train)


def _create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    금감원 CSS 평가 영역을 반영한 파생 피처를 생성한다.
    모든 파생 피처에 대해 ZeroDivision 방어 로직을 적용한다.
    """
    result = df.copy()

    # 상환 능력: DTI (신규 대출 DTI로 한정 해석)
    # income > 0 제약조건으로 보장
    result["debt_to_income_ratio"] = result["loan_amount"] / result["income"].clip(lower=1e-6)

    # 상환 능력: 월 소득 대비 월 상환 부담 비율
    # income > 0, loan_term > 0 제약조건으로 보장
    monthly_payment = result["loan_amount"] / result["loan_term"].clip(lower=1)
    monthly_income = result["income"].clip(lower=1e-6) / 12.0
    result["monthly_payment_ratio"] = monthly_payment / monthly_income

    # 신용 거래 기간: 연령 대비 신용거래 기간 비율
    # max(age, 1)로 ZeroDivision 방지
    result["credit_age_ratio"] = (
        result["credit_history_length"] / result["age"].clip(lower=1)
    )

    # 연체 정보: 거래 기간 대비 연체 빈도
    # credit_history_length=0이면 late_payment_count 값 그대로 사용
    result["late_payment_rate"] = result.apply(
        lambda row: (
            row["late_payment_count"]
            if row["credit_history_length"] == 0
            else row["late_payment_count"] / row["credit_history_length"]
        ),
        axis=1,
    )

    # 직업 안정성: 경제활동 가능 기간 대비 근속 비율
    # max(age - 18, 1)로 ZeroDivision 방지
    working_age = (result["age"] - 18).clip(lower=1)
    result["employment_stability"] = result["employment_years"] / working_age

    # 대출 구조: 월 상환 규모 (대출 집중도)
    # loan_term > 0 제약조건으로 보장
    result["loan_intensity"] = result["loan_amount"] / result["loan_term"].clip(lower=1)

    return result
