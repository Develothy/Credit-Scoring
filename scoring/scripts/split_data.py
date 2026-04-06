"""
데이터 분할 스크립트

Kaggle 변환 데이터(kaggle_transformed.csv)를 T0/T1/T2로 분할한다.
- T0 (70%): 학습용 -> data/train.csv
- T1 (15%): 백테스트 1 -> data/backtest_t1.csv
- T2 (15%): 백테스트 2 -> data/backtest_t2.csv

Stratified split으로 default rate를 유지한다.
"""

import logging
import sys
from pathlib import Path
from typing import Dict

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import scoring.config as config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def split_data(input_path: str = None) -> Dict[str, Path]:
    """
    Kaggle 변환 데이터를 T0/T1/T2로 분할한다.

    Args:
        input_path: 입력 CSV 경로 (기본: KAGGLE_TRANSFORMED_PATH)

    Returns:
        {"train": Path, "t1": Path, "t2": Path}
    """
    if input_path is None:
        input_path = str(config.KAGGLE_TRANSFORMED_PATH)

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {input_path}")

    logger.info("데이터 분할 시작: %s", input_path)
    df = pd.read_csv(input_path)
    total_count = len(df)
    logger.info("전체 데이터: %d건, default rate: %.4f", total_count, df[config.TARGET_COLUMN].mean())

    # 분할 비율
    train_ratio = config.BACKTEST_SPLIT_RATIOS["t0_train"]
    rest_ratio = 1.0 - train_ratio

    # Step 1: T0 (train) vs rest (t1 + t2)
    df_train, df_rest = train_test_split(
        df,
        test_size=rest_ratio,
        random_state=config.RANDOM_SEED,
        stratify=df[config.TARGET_COLUMN],
    )

    # Step 2: rest를 50:50으로 T1/T2 분할
    df_t1, df_t2 = train_test_split(
        df_rest,
        test_size=0.5,
        random_state=config.RANDOM_SEED,
        stratify=df_rest[config.TARGET_COLUMN],
    )

    # 인덱스 리셋
    df_train = df_train.reset_index(drop=True)
    df_t1 = df_t1.reset_index(drop=True)
    df_t2 = df_t2.reset_index(drop=True)

    # 분할 검증: customer_id 중복 없음
    train_ids = set(df_train["customer_id"])
    t1_ids = set(df_t1["customer_id"])
    t2_ids = set(df_t2["customer_id"])

    assert len(train_ids & t1_ids) == 0, "T0과 T1 간 customer_id 중복 발견"
    assert len(train_ids & t2_ids) == 0, "T0과 T2 간 customer_id 중복 발견"
    assert len(t1_ids & t2_ids) == 0, "T1과 T2 간 customer_id 중복 발견"

    # 전체 건수 검증
    assert len(df_train) + len(df_t1) + len(df_t2) == total_count, \
        "분할 후 건수 합이 원본과 불일치"

    # 저장
    output_paths = {
        "train": config.TRAIN_DATA_PATH,
        "t1": config.BACKTEST_T1_PATH,
        "t2": config.BACKTEST_T2_PATH,
    }

    df_train.to_csv(output_paths["train"], index=False)
    df_t1.to_csv(output_paths["t1"], index=False)
    df_t2.to_csv(output_paths["t2"], index=False)

    # 분할 통계 로깅
    for name, subset in [("T0(train)", df_train), ("T1(backtest)", df_t1), ("T2(backtest)", df_t2)]:
        logger.info(
            "  %s: %d건 (%.1f%%), default rate: %.4f",
            name, len(subset), len(subset) / total_count * 100, subset[config.TARGET_COLUMN].mean(),
        )

    logger.info("데이터 분할 완료")
    return output_paths


def main():
    """CLI 진입점."""
    split_data()


if __name__ == "__main__":
    main()
