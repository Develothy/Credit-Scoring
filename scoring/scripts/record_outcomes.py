"""
Outcome 기록 스크립트

백테스트 데이터셋(T1/T2)의 실제 결과(default)를 outcome_logs에 기록한다.
simulate_predictions.py와 완전히 별도로 실행된다.

중간 시점 시뮬레이션:
- default=1인 고객: 3m에 30%, 6m에 60%, 12m에 100% 부도
- default=0인 고객: 모든 시점 FALSE
"""

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scoring.config import (
    BACKTEST_INTERIM_DEFAULT_RATES,
    BACKTEST_OBSERVATION_PERIODS,
    BACKTEST_T1_PATH,
    BACKTEST_T2_PATH,
    METADATA_PATH,
    RANDOM_SEED,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def record_outcomes(
    dataset: str,
    model_version: Optional[str] = None,
    prediction_csv_path: Optional[str] = None,
) -> Dict:
    """
    백테스트 데이터셋의 실제 결과를 outcome_logs에 기록한다.

    Args:
        dataset: 't1' 또는 't2'
        model_version: 모델 버전 (기본: 메타데이터에서 추출)
        prediction_csv_path: 예측 결과 CSV 경로 (DB 미사용 시)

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

    # customer_id + default 컬럼만 읽기
    logger.info("Outcome 데이터 로드: %s", csv_path)
    df = pd.read_csv(csv_path, usecols=["customer_id", "default"])
    logger.info("로드 완료: %d건, 원본 부도율: %.4f", len(df), df["default"].mean())

    # 모델 버전 결정
    if model_version is None:
        try:
            from scoring.ml.predictor import load_metadata
            metadata = load_metadata(str(METADATA_PATH))
            model_version = metadata.get("version", "unknown")
        except FileNotFoundError:
            model_version = "unknown"

    # 예측 결과 로드 (DB 또는 CSV)
    prediction_map = _load_predictions(dataset, model_version, prediction_csv_path)
    logger.info("예측 결과 로드: %d건", len(prediction_map))

    # 중간 시점 시뮬레이션
    np.random.seed(RANDOM_SEED)
    outcomes = _simulate_outcomes(df, prediction_map, model_version)

    # DB 또는 CSV에 저장
    saved_count = _save_outcomes(outcomes, dataset)

    # 결과 요약
    summary = _compute_summary(outcomes, df)
    logger.info("Outcome 기록 완료: %s", summary)
    return summary


def _simulate_outcomes(
    df: pd.DataFrame,
    prediction_map: Dict,
    model_version: str,
) -> List[Dict]:
    """중간 시점 시뮬레이션을 수행하여 outcome 레코드를 생성한다."""
    outcomes = []
    now = datetime.now(timezone.utc)

    for _, row in df.iterrows():
        customer_id = row["customer_id"]
        default_12m = int(row["default"])

        # 예측 정보 조회
        pred_info = prediction_map.get(customer_id, {})
        predicted_pd = pred_info.get("probability_of_default", 0.0)
        predicted_grade = pred_info.get("risk_grade", "UNKNOWN")
        prediction_log_id = pred_info.get("prediction_log_id", None)

        # 중간 시점 시뮬레이션
        if default_12m == 1:
            default_3m = np.random.random() < BACKTEST_INTERIM_DEFAULT_RATES["3m"]
            default_6m = np.random.random() < BACKTEST_INTERIM_DEFAULT_RATES["6m"]
            # 논리적 일관성: 3m 부도이면 6m/12m도 부도
            if default_3m:
                default_6m = True
        else:
            default_3m = False
            default_6m = False

        # 각 시점의 관측일 계산
        period_defaults = {
            "3m": default_3m,
            "6m": default_6m,
            "12m": bool(default_12m),
        }

        period_days = {"3m": 90, "6m": 180, "12m": 365}

        for period in BACKTEST_OBSERVATION_PERIODS:
            outcome = {
                "prediction_log_id": prediction_log_id,
                "customer_id": customer_id,
                "model_version": model_version,
                "predicted_pd": predicted_pd,
                "predicted_grade": predicted_grade,
                "actual_default": period_defaults[period],
                "prediction_date": now,
                "observation_date": now + timedelta(days=period_days[period]),
                "observation_period": period,
            }
            outcomes.append(outcome)

    return outcomes


def _load_predictions(
    dataset: str,
    model_version: str,
    prediction_csv_path: Optional[str] = None,
) -> Dict:
    """
    예측 결과를 로드한다 (DB 또는 CSV).
    Returns: {customer_id: {probability_of_default, risk_grade, prediction_log_id}}
    """
    prediction_map = {}

    # CSV 기반 로드 시도
    if prediction_csv_path:
        csv_path = Path(prediction_csv_path)
    else:
        # 기본 CSV 경로
        if dataset == "t1":
            csv_path = BACKTEST_T1_PATH.parent / "predictions_t1.csv"
        else:
            csv_path = BACKTEST_T2_PATH.parent / "predictions_t2.csv"

    if csv_path.exists():
        pred_df = pd.read_csv(csv_path)
        for _, row in pred_df.iterrows():
            prediction_map[row["customer_id"]] = {
                "probability_of_default": row.get("probability_of_default", 0.0),
                "risk_grade": row.get("risk_grade", "UNKNOWN"),
                "prediction_log_id": None,
            }
        return prediction_map

    # DB에서 로드 시도
    try:
        from scoring.db.connection import get_engine, get_session_factory
        from scoring.db.models import PredictionLog
        engine = get_engine()
        SessionLocal = get_session_factory(engine)
        db = SessionLocal()
        try:
            logs = (
                db.query(PredictionLog)
                .filter(
                    PredictionLog.model_version == model_version,
                    PredictionLog.action_type == "backtest_predict",
                )
                .all()
            )
            for log in logs:
                prediction_map[log.customer_id] = {
                    "probability_of_default": log.probability_of_default,
                    "risk_grade": log.risk_grade,
                    "prediction_log_id": log.id,
                }
        finally:
            db.close()
    except Exception as e:
        logger.warning("DB에서 예측 결과 로드 실패: %s", e)

    return prediction_map


def _save_outcomes(outcomes: List[Dict], dataset: str) -> int:
    """Outcome을 DB 또는 CSV에 저장한다."""
    saved_count = 0

    # DB 저장 시도
    try:
        from scoring.db.connection import get_engine, get_session_factory
        from scoring.db.models import Base
        from scoring.repositories.outcome_log import create_outcome_logs_bulk

        engine = get_engine()
        Base.metadata.create_all(bind=engine)
        SessionLocal = get_session_factory(engine)
        db = SessionLocal()
        try:
            saved_count = create_outcome_logs_bulk(db, outcomes)
            db.commit()
            logger.info("DB에 outcome %d건 저장 완료", saved_count)
            return saved_count
        except Exception as e:
            db.rollback()
            logger.warning("DB 저장 실패, CSV로 폴백: %s", e)
        finally:
            db.close()
    except Exception as e:
        logger.warning("DB 연결 실패, CSV로 폴백: %s", e)

    # CSV 폴백
    if outcomes:
        csv_outcomes = []
        for o in outcomes:
            csv_o = dict(o)
            csv_o["prediction_date"] = str(csv_o["prediction_date"])
            csv_o["observation_date"] = str(csv_o["observation_date"])
            csv_outcomes.append(csv_o)

        if dataset == "t1":
            output_path = BACKTEST_T1_PATH.parent / "outcomes_t1.csv"
        else:
            output_path = BACKTEST_T2_PATH.parent / "outcomes_t2.csv"

        pd.DataFrame(csv_outcomes).to_csv(output_path, index=False)
        saved_count = len(outcomes)
        logger.info("CSV에 outcome %d건 저장: %s", saved_count, output_path)

    return saved_count


def _compute_summary(outcomes: List[Dict], df: pd.DataFrame) -> Dict:
    """결과 요약을 계산한다."""
    total_customers = len(df)
    original_default_rate = df["default"].mean()

    period_stats = {}
    for period in BACKTEST_OBSERVATION_PERIODS:
        period_outcomes = [o for o in outcomes if o["observation_period"] == period]
        if period_outcomes:
            default_count = sum(1 for o in period_outcomes if o["actual_default"])
            period_stats[period] = {
                "total": len(period_outcomes),
                "default_count": default_count,
                "default_rate": round(default_count / len(period_outcomes), 4),
            }

    return {
        "total_customers": total_customers,
        "total_outcomes": len(outcomes),
        "original_default_rate": round(original_default_rate, 4),
        "period_stats": period_stats,
    }


def main():
    """CLI 진입점."""
    parser = argparse.ArgumentParser(description="Outcome 기록")
    parser.add_argument("--dataset", required=True, choices=["t1", "t2"],
                        help="백테스트 데이터셋 (t1 또는 t2)")
    parser.add_argument("--model-version", default=None, help="모델 버전")
    parser.add_argument("--prediction-csv", default=None, help="예측 결과 CSV 경로")
    args = parser.parse_args()

    record_outcomes(
        dataset=args.dataset,
        model_version=args.model_version,
        prediction_csv_path=args.prediction_csv,
    )


if __name__ == "__main__":
    main()
