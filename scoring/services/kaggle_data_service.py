"""
Kaggle 데이터 다운로드/전처리 서비스

"Give Me Some Credit" 데이터셋을 다운로드하고
기존 파이프라인의 피처 스키마에 맞도록 전처리한다.
"""

import logging
import subprocess
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from scoring.config import (
    KAGGLE_DATA_DIR,
    KAGGLE_DATASET,
    RANDOM_SEED,
    REQUIRED_COLUMNS,
    TRAIN_DATA_PATH,
)

logger = logging.getLogger(__name__)

# Kaggle 컬럼 -> 내부 스키마 매핑
KAGGLE_COLUMN_MAP = {
    "age": "age",
    "MonthlyIncome": "income",
    "SeriousDlqin2yrs": "default",
}

# 연체 관련 컬럼들
LATE_PAYMENT_COLUMNS = [
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTime30-59DaysPastDueNotWorse",
]


def download_kaggle_data(output_dir: str = None) -> Path:
    """
    Kaggle API로 데이터셋을 다운로드한다.

    Args:
        output_dir: 다운로드 경로 (기본: data/kaggle/)

    Returns:
        다운로드된 CSV 파일 경로

    Raises:
        RuntimeError: 다운로드 실패 시
    """
    if output_dir is None:
        output_dir = str(KAGGLE_DATA_DIR)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / "cs-training.csv"
    if csv_path.exists():
        logger.info("이미 다운로드된 파일 사용: %s", csv_path)
        return csv_path

    logger.info("Kaggle 데이터셋 다운로드 시작: %s", KAGGLE_DATASET)

    try:
        result = subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", KAGGLE_DATASET,
                "-p", str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )

        if result.returncode != 0:
            raise RuntimeError(f"Kaggle 다운로드 실패: {result.stderr}")

        # ZIP 해제
        zip_files = list(output_path.glob("*.zip"))
        for zf in zip_files:
            with zipfile.ZipFile(zf, "r") as z:
                z.extractall(output_path)
            zf.unlink()
            logger.info("ZIP 해제 완료: %s", zf)

        if not csv_path.exists():
            # 다른 이름의 CSV 찾기
            csv_files = list(output_path.glob("*.csv"))
            if csv_files:
                csv_files[0].rename(csv_path)
            else:
                raise RuntimeError("다운로드된 CSV 파일을 찾을 수 없습니다")

        logger.info("Kaggle 데이터 다운로드 완료: %s", csv_path)
        return csv_path

    except FileNotFoundError:
        raise RuntimeError(
            "kaggle CLI가 설치되어 있지 않습니다. "
            "'pip install kaggle'로 설치하고 ~/.kaggle/kaggle.json을 설정하세요."
        )


def transform_kaggle_data(
    kaggle_csv_path: str,
    output_path: str = None,
) -> pd.DataFrame:
    """
    Kaggle 데이터를 기존 스키마에 맞게 변환한다.

    변환 작업:
    1. 컬럼명 매핑
    2. 대리변수 생성 (employment_years, loan_amount, loan_term, credit_history_length)
    3. 연체 횟수 합산
    4. 결측치 기본 처리
    5. customer_id 생성

    Args:
        kaggle_csv_path: Kaggle 원본 CSV 경로
        output_path: 변환된 CSV 저장 경로 (기본: data/train.csv)

    Returns:
        변환된 DataFrame
    """
    if output_path is None:
        output_path = str(TRAIN_DATA_PATH)

    logger.info("Kaggle 데이터 변환 시작: %s", kaggle_csv_path)
    df = pd.read_csv(kaggle_csv_path)
    original_count = len(df)
    logger.info("원본 데이터: %d건", original_count)

    # Unnamed 인덱스 컬럼 제거
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # 1. 직접 매핑 컬럼
    result = pd.DataFrame()
    result["age"] = df["age"].clip(lower=18, upper=100)
    result["default"] = df["SeriousDlqin2yrs"].astype(int)

    # 2. 소득: 결측치를 중앙값으로 대체
    income = df["MonthlyIncome"].copy()
    income_median = income.median()
    if pd.isna(income_median):
        income_median = 5000.0
    income = income.fillna(income_median)
    result["income"] = income

    # 3. 대리변수: employment_years
    np.random.seed(RANDOM_SEED)
    n_dependents = df.get("NumberOfDependents", pd.Series(np.zeros(len(df)))).fillna(0)
    base_employment = np.maximum(1, result["age"].values - 22) * (1 - 0.1 * n_dependents.values)
    noise = np.random.normal(0, 2, len(df))
    employment_years = np.clip(np.round(base_employment + noise), 1, 45).astype(int)
    result["employment_years"] = employment_years

    # 4. loan_amount: DebtRatio * MonthlyIncome
    debt_ratio = df.get("DebtRatio", pd.Series(np.ones(len(df)) * 0.3))
    debt_ratio_clipped = debt_ratio.clip(upper=5.0)
    result["loan_amount"] = np.round(debt_ratio_clipped.values * result["income"].values, 2)
    result["loan_amount"] = result["loan_amount"].clip(lower=100)

    # 5. loan_term: 고정 36개월
    result["loan_term"] = 36

    # 6. credit_history_length
    result["credit_history_length"] = np.maximum(1, result["age"].values - 20)

    # 7. late_payment_count: 3개 연체 컬럼 합산
    late_total = pd.Series(np.zeros(len(df)), dtype=int)
    for col in LATE_PAYMENT_COLUMNS:
        if col in df.columns:
            # 96, 98 등 이상치는 해당 컬럼 중앙값으로 대체
            col_data = df[col].copy()
            col_median = col_data[col_data < 90].median()
            if pd.isna(col_median):
                col_median = 0
            col_data = col_data.where(col_data < 90, col_median)
            late_total += col_data.fillna(0).astype(int)
    result["late_payment_count"] = late_total.clip(upper=50)

    # 8. customer_id 생성
    result.insert(0, "customer_id", [f"KGL_{i:06d}" for i in range(1, len(result) + 1)])

    # 필수 컬럼 확인
    missing = set(REQUIRED_COLUMNS) - set(result.columns)
    if missing:
        raise ValueError(f"변환 후 필수 컬럼 누락: {missing}")

    # 저장
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    logger.info(
        "Kaggle 데이터 변환 완료: %d건 -> %d건, 저장: %s",
        original_count, len(result), output_path,
    )

    return result
