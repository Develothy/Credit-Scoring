"""
백테스팅 리포트 생성 스크립트

prediction_log + outcome_log를 비교하여 판별력을 재검증한다.
시점별(3m, 6m, 12m) AUC, KS, Gini, Brier Score, PSI를 산출하고
등급별 실제 부도율 vs 예측 PD 평균을 분석한다.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scoring.config import (
    BACKTEST_T1_PATH,
    BACKTEST_T2_PATH,
    METADATA_PATH,
    TRAIN_DATA_PATH,
)
from scoring.services.backtest_service import BacktestService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_backtest(
    dataset: str,
    model_version: Optional[str] = None,
    outcomes_csv_path: Optional[str] = None,
) -> Dict:
    """
    백테스팅 리포트를 생성한다.

    Args:
        dataset: 't1' 또는 't2'
        model_version: 모델 버전 (기본: 메타데이터에서 추출)
        outcomes_csv_path: outcome CSV 경로 (DB 미사용 시)

    Returns:
        리포트 dict
    """
    # 모델 메타데이터 로드
    train_metrics = _load_train_metrics()

    if model_version is None:
        model_version = train_metrics.get("version", "unknown")

    # Outcome 데이터 로드
    outcomes_data = _load_outcomes(dataset, model_version, outcomes_csv_path)

    if not outcomes_data:
        raise ValueError(f"Outcome 데이터가 비어있습니다 (dataset={dataset})")

    logger.info("Outcome 데이터 로드: %d건", len(outcomes_data))

    # 학습 데이터 PD 분포 (PSI 계산용)
    train_pd_distribution = _load_train_pd_distribution()

    # 리포트 생성
    service = BacktestService()
    report = service.generate_report(
        outcomes_data=outcomes_data,
        train_metrics=train_metrics.get("metrics", train_metrics),
        model_version=model_version,
        dataset=dataset,
        train_pd_distribution=train_pd_distribution,
    )

    # 저장 및 출력
    filepath = service.save_report(report)
    service.print_summary(report)

    logger.info("리포트 저장 완료: %s", filepath)
    return report


def _load_train_metrics() -> Dict:
    """학습 시점 메타데이터를 로드한다."""
    try:
        from scoring.ml.predictor import load_metadata
        return load_metadata(str(METADATA_PATH))
    except FileNotFoundError:
        logger.warning("모델 메타데이터를 찾을 수 없습니다: %s", METADATA_PATH)
        return {"metrics": {"validation_auc": 0.8, "ks_statistic": 40, "gini_coefficient": 0.6, "brier_score": 0.1}}


def _load_outcomes(
    dataset: str,
    model_version: str,
    outcomes_csv_path: Optional[str] = None,
) -> List[Dict]:
    """Outcome 데이터를 로드한다 (DB 또는 CSV)."""
    outcomes = []

    # CSV 기반 로드
    if outcomes_csv_path:
        csv_path = Path(outcomes_csv_path)
    else:
        if dataset == "t1":
            csv_path = BACKTEST_T1_PATH.parent / "outcomes_t1.csv"
        else:
            csv_path = BACKTEST_T2_PATH.parent / "outcomes_t2.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            actual_default_val = row.get("actual_default", False)
            if isinstance(actual_default_val, str):
                actual_default_val = actual_default_val.lower() == "true"
            outcomes.append({
                "predicted_pd": float(row.get("predicted_pd", 0.0)),
                "predicted_grade": str(row.get("predicted_grade", "UNKNOWN")),
                "actual_default": bool(actual_default_val),
                "observation_period": str(row.get("observation_period", "12m")),
            })
        return outcomes

    # DB 로드 시도
    try:
        from scoring.db.connection import get_engine, get_session_factory
        from scoring.repositories.outcome_log import get_outcomes_by_model_and_period
        from scoring.config import BACKTEST_OBSERVATION_PERIODS

        engine = get_engine()
        SessionLocal = get_session_factory(engine)
        db = SessionLocal()
        try:
            for period in BACKTEST_OBSERVATION_PERIODS:
                logs = get_outcomes_by_model_and_period(db, model_version, period)
                for log in logs:
                    outcomes.append({
                        "predicted_pd": log.predicted_pd,
                        "predicted_grade": log.predicted_grade,
                        "actual_default": log.actual_default,
                        "observation_period": log.observation_period,
                    })
        finally:
            db.close()
    except Exception as e:
        logger.warning("DB에서 outcome 로드 실패: %s", e)

    return outcomes


def _load_train_pd_distribution() -> Optional[np.ndarray]:
    """학습 데이터의 PD 분포를 로드한다 (PSI 계산용)."""
    try:
        if TRAIN_DATA_PATH.exists():
            from scoring.config import FEATURE_COLUMNS, MODEL_PATH
            from scoring.ml.predictor import Predictor, load_model, predict

            df = pd.read_csv(TRAIN_DATA_PATH)
            predictor = Predictor()
            model = load_model(str(MODEL_PATH), predictor=predictor)

            # 샘플링하여 PD 분포 추출 (전체를 사용하면 느림)
            sample_size = min(5000, len(df))
            sample_df = df.sample(n=sample_size, random_state=42)

            pds = []
            for _, row in sample_df.iterrows():
                input_dict = {col: row[col] for col in FEATURE_COLUMNS}
                result = predict(model, input_dict, include_explanations=False, predictor=predictor)
                pds.append(result["probability_of_default"])

            return np.array(pds)
    except Exception as e:
        logger.warning("학습 데이터 PD 분포 로드 실패: %s", e)

    return None


def main():
    """CLI 진입점."""
    parser = argparse.ArgumentParser(description="백테스팅 리포트 생성")
    parser.add_argument("--dataset", required=True, choices=["t1", "t2"],
                        help="백테스트 데이터셋 (t1 또는 t2)")
    parser.add_argument("--model-version", default=None, help="모델 버전")
    parser.add_argument("--outcomes-csv", default=None, help="Outcome CSV 경로")
    args = parser.parse_args()

    run_backtest(
        dataset=args.dataset,
        model_version=args.model_version,
        outcomes_csv_path=args.outcomes_csv,
    )


if __name__ == "__main__":
    main()
