"""
PSI 기반 데이터 드리프트 모니터링 CLI 스크립트

예측 로그 기반으로 피처별 PSI를 계산하고 결과를 출력/DB 저장한다.
PSI > 0.25 시 action_required 알림을 발생시킨다.

사용법:
    python -m scoring.scripts.monitor_drift [--reference PATH] [--current PATH]
    python -m scoring.scripts.monitor_drift --from-db --days 7

PSI 기준값:
    < 0.10  : 안정 (Stable)
    0.10~0.25: 주의 (Warning)
    >= 0.25 : 재구축 검토 (Action Required)
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scoring.config import FEATURE_COLUMNS, DERIVED_FEATURES, PSI_THRESHOLDS
from scoring.ml.monitoring import calculate_feature_psi, get_psi_status

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ALL_FEATURES = FEATURE_COLUMNS + DERIVED_FEATURES


def load_reference_data(path: str) -> pd.DataFrame:
    """학습 시점의 기준 데이터를 로드한다."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Reference data not found: {path}")
    return pd.read_csv(path)


def load_current_data(path: str) -> pd.DataFrame:
    """현재 입력 데이터를 로드한다."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Current data not found: {path}")
    return pd.read_csv(path)


def load_current_data_from_db(days: int = 7) -> pd.DataFrame:
    """
    예측 로그에서 최근 N일간의 입력 데이터를 조회한다.

    Args:
        days: 조회 기간 (일)

    Returns:
        입력 데이터 DataFrame
    """
    from scoring.db.connection import get_engine, get_session_factory
    from scoring.db.models import PredictionLog
    from datetime import timedelta

    engine = get_engine()
    SessionLocal = get_session_factory(engine)
    db = SessionLocal()

    try:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        logs = (
            db.query(PredictionLog)
            .filter(PredictionLog.created_at >= cutoff)
            .all()
        )

        if not logs:
            logger.warning("No prediction logs found in the last %d days", days)
            return pd.DataFrame()

        records = []
        for log in logs:
            if log.input_data:
                input_data = log.input_data if isinstance(log.input_data, dict) else json.loads(log.input_data)
                records.append(input_data)

        if not records:
            logger.warning("No valid input data found in prediction logs")
            return pd.DataFrame()

        return pd.DataFrame(records)
    finally:
        db.close()


def compute_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list = None,
) -> dict:
    """
    기준 데이터와 현재 데이터 간 피처별 PSI를 계산한다.

    Args:
        reference_df: 학습 시점 데이터
        current_df: 현재 데이터
        features: 검사할 피처 목록 (None이면 전체)

    Returns:
        피처별 PSI 결과 dict
    """
    if features is None:
        features = ALL_FEATURES

    available_features = [f for f in features if f in reference_df.columns and f in current_df.columns]
    if not available_features:
        logger.error("No common features found between reference and current data")
        return {}

    expected_data = {f: reference_df[f].dropna().values for f in available_features}
    actual_data = {f: current_df[f].dropna().values for f in available_features}

    return calculate_feature_psi(expected_data, actual_data)


def save_results_to_db(results: dict, reference_source: str, current_source: str):
    """
    PSI 계산 결과를 DB에 저장한다.

    drift_monitoring 테이블이 없으면 로그로만 기록한다.
    """
    try:
        from scoring.db.connection import get_engine, get_session_factory
        from sqlalchemy import text

        engine = get_engine()
        SessionLocal = get_session_factory(engine)
        db = SessionLocal()

        try:
            result_json = json.dumps(results, ensure_ascii=False)
            now = datetime.now(timezone.utc).isoformat()

            # 간단한 방식: prediction_log 테이블의 action_type='drift_check'로 기록
            db.execute(
                text("""
                    INSERT INTO prediction_logs
                    (customer_id, accessed_by, action_type, model_version, input_data,
                     probability_of_default, risk_grade, created_at)
                    VALUES (:cid, :accessed_by, :action_type, :model_version, :input_data,
                            :pd, :rg, :created_at)
                """),
                {
                    "cid": "SYSTEM",
                    "accessed_by": "monitor_drift",
                    "action_type": "drift_check",
                    "model_version": "N/A",
                    "input_data": result_json,
                    "pd": 0.0,
                    "rg": "N/A",
                    "created_at": now,
                },
            )
            db.commit()
            logger.info("Drift check results saved to DB")
        finally:
            db.close()
    except Exception as e:
        logger.warning("Failed to save drift results to DB: %s", e)


def print_report(results: dict):
    """PSI 결과를 콘솔에 출력한다."""
    print("\n" + "=" * 60)
    print("Data Drift Monitoring Report (PSI)")
    print("=" * 60)
    print(f"{'Feature':<30} {'PSI':>10} {'Status':<20}")
    print("-" * 60)

    action_required = []
    warnings = []

    for feature, data in sorted(results.items()):
        psi = data["psi"]
        status = data["status"]
        print(f"{feature:<30} {psi:>10.6f} {status:<20}")

        if status == "action_required":
            action_required.append(feature)
        elif status == "warning":
            warnings.append(feature)

    print("-" * 60)
    print(f"Total features checked: {len(results)}")
    print(f"Stable: {len(results) - len(warnings) - len(action_required)}")
    print(f"Warning: {len(warnings)}")
    print(f"Action Required: {len(action_required)}")

    if action_required:
        print("\n[ACTION REQUIRED] The following features show significant drift:")
        for f in action_required:
            print(f"  - {f} (PSI={results[f]['psi']:.4f})")
        print("Model retraining is recommended.")

    if warnings:
        print("\n[WARNING] The following features show moderate drift:")
        for f in warnings:
            print(f"  - {f} (PSI={results[f]['psi']:.4f})")

    print("=" * 60)

    return len(action_required)


def main():
    """CLI 진입점."""
    parser = argparse.ArgumentParser(
        description="PSI-based data drift monitoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--reference",
        type=str,
        help="Path to reference (training) data CSV",
    )
    parser.add_argument(
        "--current",
        type=str,
        help="Path to current data CSV",
    )
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="Load current data from prediction logs in DB",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Number of days to look back for DB data (default: 7)",
    )
    parser.add_argument(
        "--save-db",
        action="store_true",
        help="Save results to DB",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output JSON file path",
    )

    args = parser.parse_args()

    # 기준 데이터 로드
    if args.reference:
        reference_df = load_reference_data(args.reference)
    else:
        from scoring.config import TRAIN_DATA_PATH
        if TRAIN_DATA_PATH.exists():
            reference_df = load_reference_data(str(TRAIN_DATA_PATH))
            logger.info("Using default training data as reference: %s", TRAIN_DATA_PATH)
        else:
            logger.error("No reference data specified and default training data not found")
            sys.exit(1)

    # 현재 데이터 로드
    if args.from_db:
        current_df = load_current_data_from_db(days=args.days)
        current_source = f"prediction_logs (last {args.days} days)"
    elif args.current:
        current_df = load_current_data(args.current)
        current_source = args.current
    else:
        logger.error("Specify --current PATH or --from-db")
        sys.exit(1)

    if current_df.empty:
        logger.error("No current data available for drift check")
        sys.exit(1)

    # PSI 계산
    logger.info(
        "Computing PSI: reference=%d rows, current=%d rows",
        len(reference_df),
        len(current_df),
    )
    results = compute_drift(reference_df, current_df)

    if not results:
        logger.error("No drift results computed")
        sys.exit(1)

    # 결과 출력
    action_count = print_report(results)

    # JSON 출력
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info("Results saved to %s", output_path)

    # DB 저장
    if args.save_db:
        save_results_to_db(
            results,
            reference_source=args.reference or str(TRAIN_DATA_PATH),
            current_source=current_source,
        )

    # action_required가 있으면 exit code 1
    if action_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
