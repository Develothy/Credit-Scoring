"""
예측 시뮬레이션 스크립트

백테스트 데이터셋(T1/T2)의 고객을 등록하고 예측을 수행한다.
FEATURE_COLUMNS만 사용하며 default 컬럼에 접근하지 않는다 (look-ahead bias 방지).

DB가 없는 환경에서도 CSV 기반으로 동작하도록 지원한다.
"""

import argparse
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scoring.config import (
    BACKTEST_T1_PATH,
    BACKTEST_T2_PATH,
    FEATURE_COLUMNS,
    MODEL_DIR,
    MODEL_PATH,
    METADATA_PATH,
    RANDOM_SEED,
    REQUIRED_CONSENT_TYPES_FOR_PREDICT,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# CSV에서 읽을 컬럼: FEATURE_COLUMNS + customer_id만 (default 접근 금지)
COLS_TO_READ = ["customer_id"] + FEATURE_COLUMNS


def simulate_predictions(
    dataset: str,
    model_version: Optional[str] = None,
    model_path: Optional[str] = None,
    csv_output: bool = False,
) -> dict:
    """
    백테스트 데이터셋의 고객을 등록하고 예측을 수행한다.

    Args:
        dataset: 't1' 또는 't2'
        model_version: 사용할 모델 버전 (기본: 활성 모델)
        model_path: 모델 파일 경로 (기본: MODEL_PATH)
        csv_output: True이면 CSV로도 결과를 저장한다

    Returns:
        결과 요약 dict
    """
    # 데이터 경로 결정
    if dataset == "t1":
        csv_path = BACKTEST_T1_PATH
    elif dataset == "t2":
        csv_path = BACKTEST_T2_PATH
    else:
        raise ValueError(f"dataset은 't1' 또는 't2'여야 합니다: {dataset}")

    if not csv_path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {csv_path}")

    # FEATURE_COLUMNS + customer_id만 읽기 (look-ahead bias 방지)
    logger.info("데이터 로드 시작: %s (FEATURE_COLUMNS만 사용)", csv_path)
    df = pd.read_csv(csv_path, usecols=COLS_TO_READ)

    # default 컬럼이 DataFrame에 없음을 검증
    assert "default" not in df.columns, \
        "CRITICAL: default 컬럼이 DataFrame에 포함되어 있습니다 (look-ahead bias)"

    logger.info("로드 완료: %d건, 컬럼: %s", len(df), list(df.columns))

    # 모델 로드
    if model_path is None:
        model_path = str(MODEL_PATH)

    from scoring.ml.predictor import Predictor, load_model, predict, load_metadata
    predictor = Predictor()
    model = load_model(model_path, predictor=predictor)

    # 모델 버전 결정
    if model_version is None:
        try:
            metadata = load_metadata(str(METADATA_PATH))
            model_version = metadata.get("version", "unknown")
        except FileNotFoundError:
            model_version = "unknown"

    logger.info("모델 로드 완료: version=%s", model_version)

    # DB 세션 시도
    db = _get_db_session()

    results = []
    success_count = 0
    fail_count = 0
    start_time = time.time()

    for idx, row in df.iterrows():
        customer_id = row["customer_id"]
        input_dict = {col: row[col] for col in FEATURE_COLUMNS}

        try:
            # DB 모드: 고객 등록 + 동의 + 예측
            if db is not None:
                _ensure_customer_and_consent(db, customer_id, input_dict)

            # 예측 수행
            pred_result = predict(model, input_dict, include_explanations=False, predictor=predictor)

            pred_record = {
                "customer_id": customer_id,
                "model_version": model_version,
                "probability_of_default": pred_result["probability_of_default"],
                "risk_grade": pred_result["risk_grade"],
            }

            # DB에 prediction_log 저장
            if db is not None:
                try:
                    from scoring.repositories.prediction_log import create_prediction_log
                    create_prediction_log(
                        db=db,
                        customer_id=customer_id,
                        accessed_by="backtest_simulator",
                        action_type="backtest_predict",
                        model_version=model_version,
                        input_data=input_dict,
                        probability_of_default=pred_result["probability_of_default"],
                        risk_grade=pred_result["risk_grade"],
                        feature_contributions={},
                        response_time_ms=0,
                    )
                except Exception as e:
                    logger.debug("prediction_log 저장 실패: %s", e)

            results.append(pred_record)
            success_count += 1

        except Exception as e:
            logger.debug("예측 실패 (customer_id=%s): %s", customer_id, e)
            fail_count += 1

        # 진행률 로깅
        if (idx + 1) % 1000 == 0:
            elapsed = time.time() - start_time
            logger.info("  진행: %d/%d건 (%.1fs)", idx + 1, len(df), elapsed)

    # DB 커밋
    if db is not None:
        try:
            db.commit()
        except Exception as e:
            logger.warning("DB commit 실패: %s", e)
            try:
                db.rollback()
            except Exception:
                pass
        finally:
            db.close()

    # CSV 출력
    if csv_output and results:
        output_path = csv_path.parent / f"predictions_{dataset}.csv"
        pd.DataFrame(results).to_csv(output_path, index=False)
        logger.info("예측 결과 CSV 저장: %s", output_path)

    # 결과 요약
    elapsed = time.time() - start_time
    if results:
        pds = [r["probability_of_default"] for r in results]
        grades = pd.Series([r["risk_grade"] for r in results])
        summary = {
            "dataset": dataset,
            "total": len(df),
            "success": success_count,
            "fail": fail_count,
            "mean_pd": sum(pds) / len(pds),
            "grade_distribution": grades.value_counts().to_dict(),
            "elapsed_seconds": round(elapsed, 2),
        }
    else:
        summary = {
            "dataset": dataset,
            "total": len(df),
            "success": 0,
            "fail": fail_count,
            "mean_pd": 0.0,
            "grade_distribution": {},
            "elapsed_seconds": round(elapsed, 2),
        }

    logger.info("예측 시뮬레이션 완료: %s", summary)
    return summary


def _get_db_session():
    """DB 세션을 얻는다. 실패 시 None 반환."""
    try:
        from scoring.db.connection import get_engine, get_session_factory
        from scoring.db.models import Base
        engine = get_engine()
        Base.metadata.create_all(bind=engine)
        SessionLocal = get_session_factory(engine)
        return SessionLocal()
    except Exception as e:
        logger.warning("DB 연결 실패, CSV 전용 모드로 동작합니다: %s", e)
        return None


def _ensure_customer_and_consent(db, customer_id: str, input_dict: dict):
    """고객 등록 및 동의 처리 (이미 존재하면 skip)."""
    from scoring.repositories.customer import get_customer_by_id, create_customer
    from scoring.repositories.consent_log import create_consent_log

    customer = get_customer_by_id(db, customer_id)
    if customer is None:
        try:
            create_customer(
                db=db,
                customer_id=customer_id,
                **input_dict,
            )
        except Exception:
            db.rollback()
            return

        # 3종 동의 처리
        now = datetime.now(timezone.utc)
        for consent_type in REQUIRED_CONSENT_TYPES_FOR_PREDICT:
            try:
                create_consent_log(
                    db=db,
                    customer_id=customer_id,
                    consent_type=consent_type,
                    consented=True,
                    consented_at=now,
                    channel="api",
                )
            except Exception:
                pass


def main():
    """CLI 진입점."""
    parser = argparse.ArgumentParser(description="예측 시뮬레이션")
    parser.add_argument("--dataset", required=True, choices=["t1", "t2"],
                        help="백테스트 데이터셋 (t1 또는 t2)")
    parser.add_argument("--model-version", default=None, help="모델 버전")
    parser.add_argument("--csv-output", action="store_true", help="CSV 결과 출력")
    args = parser.parse_args()

    simulate_predictions(
        dataset=args.dataset,
        model_version=args.model_version,
        csv_output=args.csv_output,
    )


if __name__ == "__main__":
    main()
