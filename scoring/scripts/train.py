"""
학습 실행 스크립트 (CLI)

합성 데이터 생성 -> 데이터 로드 -> 전처리 -> 모델 학습 -> 검증 -> 저장을
일괄 수행하는 진입점이다.
"""

import logging
import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scoring.config import (
    METADATA_PATH,
    MODEL_PATH,
    TRAIN_DATA_PATH,
)
from scoring.ml.data_generator import generate_training_data
from scoring.ml.data_loader import load_data
from scoring.ml.preprocessor import preprocess
from scoring.ml.trainer import save_metadata, save_model, train

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    """학습 파이프라인 전체를 실행한다."""
    logger.info("=" * 60)
    logger.info("Credit Scoring Model Training Started")
    logger.info("=" * 60)

    # 1. 합성 데이터 생성 (파일이 없는 경우)
    if not TRAIN_DATA_PATH.exists():
        logger.info("[1/5] Generating synthetic training data")
        generate_training_data(str(TRAIN_DATA_PATH))
    else:
        logger.info("[1/5] Using existing training data: %s", TRAIN_DATA_PATH)

    # 2. 데이터 로드
    logger.info("[2/5] Loading and validating data")
    df = load_data(str(TRAIN_DATA_PATH))

    # 3. 전처리
    logger.info("[3/5] Preprocessing and feature engineering")
    df_processed = preprocess(df, is_train=True)

    # 4. 모델 학습
    logger.info("[4/5] Training and evaluating model")
    model, metrics = train(df_processed)

    # 5. 모델 및 메타데이터 저장
    logger.info("[5/5] Saving model and metadata")
    model_hash = save_model(model, str(MODEL_PATH))
    save_metadata(metrics, str(METADATA_PATH), model_hash=model_hash)

    # 6. DB에 모델 버전 등록 (가능한 경우)
    logger.info("[6/6] Registering model version")
    version = _register_model_version(model, metrics, df_processed)

    # DB 등록 성공 시 version으로 메타데이터 재저장
    if version:
        save_metadata(metrics, str(METADATA_PATH), version=version, model_hash=model_hash)

    # 결과 출력
    logger.info("=" * 60)
    logger.info("Training completed!")
    logger.info("  Model version     : %s", version or "DB not connected")
    logger.info("  Train AUC         : %.4f", metrics["train_auc"])
    logger.info("  Validation AUC    : %.4f", metrics["validation_auc"])
    logger.info("  F1-score          : %.4f", metrics["f1"])
    logger.info("  Precision         : %.4f", metrics["precision"])
    logger.info("  Recall            : %.4f", metrics["recall"])
    logger.info("  PR-AUC            : %.4f", metrics["pr_auc"])
    logger.info("  KS statistic      : %.2f", metrics.get("ks_statistic", 0))
    logger.info("  Gini coefficient  : %.4f", metrics.get("gini_coefficient", 0))
    logger.info("  Brier Score       : %.4f", metrics.get("brier_score", 0))
    logger.info("  AR                : %.4f", metrics.get("accuracy_ratio", 0))
    logger.info("  Overfit gap       : %.4f", abs(metrics["train_auc"] - metrics["validation_auc"]))
    logger.info("  Model file        : %s", MODEL_PATH)
    logger.info("  Metadata file     : %s", METADATA_PATH)
    logger.info("=" * 60)

    return metrics


def _register_model_version(model, metrics, df_processed):
    """DB에 모델 버전을 등록한다. DB 연결 실패 시 None을 반환한다."""
    try:
        from scoring.db.connection import get_engine, get_session_factory
        from scoring.db.models import Base
        from scoring.ml.preprocessor import get_clip_bounds
        from scoring.services.model_version_service import register_trained_model

        engine = get_engine()
        Base.metadata.create_all(bind=engine)
        SessionLocal = get_session_factory(engine)
        db = SessionLocal()
        try:
            version = register_trained_model(
                db=db,
                model=model,
                metrics=metrics,
                df=df_processed,
                data_source="synthetic",
                clip_bounds=get_clip_bounds(),
                strict=False,  # 합성 데이터는 PoC 모드
            )
            return version
        finally:
            db.close()
    except Exception as e:
        logger.warning("Model version DB registration failed (file save completed): %s", e)
        return None


if __name__ == "__main__":
    main()
