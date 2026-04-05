"""
데이터 로드 및 검증 모듈

CSV 파일을 읽어 DataFrame으로 변환하고,
필수 컬럼 존재 여부 및 데이터 타입을 검증한다.
customer_id는 학습 피처에서 명시적으로 제외한다.
"""

import logging

import pandas as pd

from scoring.config import REQUIRED_COLUMNS

logger = logging.getLogger(__name__)


def load_data(path: str) -> pd.DataFrame:
    """
    CSV 파일을 로드하고 검증한 뒤 customer_id를 제거하여 반환한다.

    Args:
        path: CSV 파일 경로

    Returns:
        검증 완료된 DataFrame (customer_id 컬럼 제거됨)

    Raises:
        FileNotFoundError: 파일이 존재하지 않을 경우
        ValueError: 데이터 검증 실패 시
    """
    logger.info("데이터 로드 시작: %s", path)

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("빈 DataFrame이 로드되었습니다.")

    # 필수 컬럼 존재 확인
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {missing_columns}")

    # 수치형 컬럼 타입 검증
    numeric_columns = [c for c in REQUIRED_COLUMNS if c != "customer_id"]
    for col in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"컬럼 '{col}'의 타입이 numeric이 아닙니다: {df[col].dtype}")

    # customer_id 제거 (개인정보보호법 대응)
    df = df.drop(columns=["customer_id"])
    logger.info(
        "데이터 로드 완료: %d건, 컬럼=%s",
        len(df),
        list(df.columns),
    )

    return df
