"""
Kaggle 데이터 다운로드 CLI 스크립트

사용법:
    python -m scoring.scripts.download_kaggle_data [--output-dir DATA_DIR]
"""

import argparse
import logging
import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scoring.services.kaggle_data_service import download_kaggle_data, transform_kaggle_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Kaggle 데이터 다운로드 및 전처리")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="���운로드 경로 (기본: data/kaggle/)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="다운로드 건너뛰기 (이미 다운로드된 파일 사용)",
    )
    args = parser.parse_args()

    try:
        if not args.skip_download:
            csv_path = download_kaggle_data(args.output_dir)
        else:
            from scoring.config import KAGGLE_DATA_DIR
            csv_path = KAGGLE_DATA_DIR / "cs-training.csv"
            if not csv_path.exists():
                logger.error("CSV 파일을 찾을 수 없습니다: %s", csv_path)
                sys.exit(1)

        transform_kaggle_data(str(csv_path))
        logger.info("전체 처리 완료")

    except RuntimeError as e:
        logger.error("오류: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
