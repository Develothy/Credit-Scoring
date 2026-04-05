"""
합성 학습 데이터 생성 모듈

현실적 피처 상관관계를 반영하여 1,000건의 합성 데이터를 생성한다.
금감원 CSS 기준에 부합하는 피처 간 상관관계 규칙을 적용한다.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scoring.config import DATA_GENERATION, RANDOM_SEED

logger = logging.getLogger(__name__)


def generate_training_data(output_path: str) -> pd.DataFrame:
    """
    현실적 피처 상관관계를 반영한 합성 학습 데이터를 생성한다.

    Args:
        output_path: 저장할 CSV 파일 경로

    Returns:
        생성된 DataFrame
    """
    np.random.seed(RANDOM_SEED)
    n = DATA_GENERATION["n_samples"]
    outlier_ratio = DATA_GENERATION["outlier_ratio"]
    n_outliers = int(n * outlier_ratio)
    n_normal = n - n_outliers

    logger.info("합성 데이터 생성 시작: %d건 (이상치 %d건 포함)", n, n_outliers)

    # 정상 데이터 생성
    df_normal = _generate_normal_samples(n_normal)

    # 이상치 데이터 생성
    df_outliers = _generate_outlier_samples(n_outliers)

    df = pd.concat([df_normal, df_outliers], ignore_index=True)

    # 부도 여부 결정 (피처 상관관계 반영)
    df["default"] = _determine_default(df)

    # customer_id 생성
    df.insert(0, "customer_id", [f"CUST_{i:05d}" for i in range(1, n + 1)])

    # 셔플
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # 저장
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    default_rate = df["default"].mean()
    logger.info("합성 데이터 생성 완료: %d건, 부도율=%.2f%%", len(df), default_rate * 100)

    return df


def _generate_normal_samples(n: int) -> pd.DataFrame:
    """정상 범위의 샘플을 생성한다."""
    # 나이: 18~70세, 정규분포 기반
    age = np.clip(np.random.normal(40, 12, n).astype(int), 18, 70)

    # 근속연수: 나이와 상관관계 반영 (나이가 높을수록 근속 가능 범위 넓음)
    max_employment = np.clip(age - 18, 0, 50)
    employment_years = np.clip(
        (max_employment * np.random.beta(2, 3, n)).astype(int), 0, max_employment
    )

    # 소득: 로그정규분포, 근속연수와 양의 상관
    base_income = np.random.lognormal(mean=10.5, sigma=0.6, size=n)
    income_boost = 1 + employment_years * 0.03
    income = np.round(base_income * income_boost, 2)

    # 대출 금액: 로그정규분포, 소득과 상관
    dti_ratio = np.random.beta(2, 5, n) * 0.8 + 0.05  # DTI 5~85%
    loan_amount = np.round(income * dti_ratio, 2)
    loan_amount = np.clip(loan_amount, 1000, None)

    # 대출 기간: 12~60개월
    loan_term = np.random.choice([12, 24, 36, 48, 60], size=n, p=[0.1, 0.2, 0.35, 0.2, 0.15])

    # 신용거래 기간: 나이와 양의 상관
    max_credit_years = np.clip(age - 18, 0, 50)
    credit_history_length = np.clip(
        (max_credit_years * np.random.beta(3, 2, n)).astype(int), 0, max_credit_years
    )

    # 연체 횟수: 소득과 음의 상관
    income_quantile = pd.Series(income).rank(pct=True).values
    late_base_prob = 0.3 * (1 - income_quantile)
    late_payment_count = np.random.poisson(lam=late_base_prob * 3, size=n)
    late_payment_count = np.clip(late_payment_count, 0, 15)

    return pd.DataFrame({
        "age": age,
        "income": income,
        "employment_years": employment_years,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "credit_history_length": credit_history_length,
        "late_payment_count": late_payment_count,
    })


def _generate_outlier_samples(n: int) -> pd.DataFrame:
    """이상치 샘플을 생성한다 (극단적 값 포함)."""
    age = np.random.choice([18, 19, 65, 70, 75, 80, 85, 90, 95, 100], size=n)
    income = np.round(np.random.choice(
        [5000, 8000, 200000, 300000, 500000], size=n
    ).astype(float), 2)
    employment_years = np.random.choice([0, 0, 1, 30, 40], size=n)
    loan_amount = np.round(np.random.choice(
        [500, 1000, 100000, 200000, 500000], size=n
    ).astype(float), 2)
    loan_term = np.random.choice([6, 12, 60, 72, 84], size=n)
    credit_history_length = np.random.choice([0, 0, 1, 25, 40], size=n)
    late_payment_count = np.random.choice([0, 5, 10, 15, 20], size=n)

    return pd.DataFrame({
        "age": age,
        "income": income,
        "employment_years": employment_years,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "credit_history_length": credit_history_length,
        "late_payment_count": late_payment_count,
    })


def _determine_default(df: pd.DataFrame) -> np.ndarray:
    """
    피처 상관관계를 반영하여 부도 여부를 결정한다.
    부도율을 10~15% 범위로 조절한다.
    """
    n = len(df)

    # 부도 확률 점수 계산
    scores = np.zeros(n)

    # DTI가 높을수록 부도율 증가
    dti = df["loan_amount"] / df["income"].clip(lower=1)
    scores += (dti - dti.median()) / dti.std() * 0.3

    # 연체 횟수가 많을수록 부도율 증가
    late = df["late_payment_count"]
    scores += (late - late.median()) / max(late.std(), 1) * 0.3

    # 근속연수가 짧을수록 부도율 증가
    emp = df["employment_years"]
    scores -= (emp - emp.median()) / max(emp.std(), 1) * 0.15

    # 소득이 낮을수록 부도율 증가
    inc = df["income"]
    scores -= (inc - inc.median()) / max(inc.std(), 1) * 0.15

    # 신용거래 기간이 짧을수록 부도율 증가
    credit = df["credit_history_length"]
    scores -= (credit - credit.median()) / max(credit.std(), 1) * 0.1

    # 관측 불가능한 요인을 시뮬레이션하는 노이즈 추가 (실무 데이터의 불확실성 반영)
    # 노이즈 수준은 신호 대비 충분히 크게 설정하여 train_auc=1.0 과적합을 방지하되,
    # AUC >= 0.7 기준은 유지할 수 있도록 조정한다.
    noise = np.random.normal(0, 0.6, n)
    scores += noise

    # 시그모이드 변환 후 임계값으로 부도 결정
    proba = 1 / (1 + np.exp(-scores))

    # 부도율 10~15% 목표로 임계값 조정
    target_rate = 0.12
    threshold = np.quantile(proba, 1 - target_rate)

    default = (proba >= threshold).astype(int)

    actual_rate = default.mean()
    logger.info("부도율: %.2f%% (목표: %.0f%%)", actual_rate * 100, target_rate * 100)

    return default
