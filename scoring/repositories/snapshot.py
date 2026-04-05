"""
데이터 스냅샷 리포지토리

학습 데이터 스냅샷의 생성, 조회, 중복 방지를 담당한다.
피처별 통계 요약(feature_values)도 함께 관리한다.
"""

import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from scoring.config import SNAPSHOTS_DIR
from scoring.db.models import DataSnapshot, FeatureValue

logger = logging.getLogger(__name__)


def compute_data_hash(df: pd.DataFrame) -> str:
    """DataFrame의 SHA-256 해시를 계산한다."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def create_snapshot(
    db: Session,
    df: pd.DataFrame,
    snapshot_name: str,
    data_source: str,
    feature_list: list,
    target_column: str = "default",
    preprocessing_config: dict = None,
) -> DataSnapshot:
    """
    학습 데이터 스냅샷을 생성한다.

    동일 해시의 스냅샷이 이미 존재하면 재사용한다.

    Args:
        db: DB 세션
        df: 학습 데이터 DataFrame
        snapshot_name: 스냅샷 식별명
        data_source: 데이터 출처
        feature_list: 사용된 피처 목록
        target_column: 타겟 컬럼명
        preprocessing_config: 전처리 설정

    Returns:
        DataSnapshot 인스턴스 (신규 또는 기존)
    """
    data_hash = compute_data_hash(df)

    # 중복 검사
    existing = db.query(DataSnapshot).filter(DataSnapshot.data_hash == data_hash).first()
    if existing:
        logger.info("동일 해시의 스냅샷 재사용: %s (hash=%s...)", existing.snapshot_name, data_hash[:16])
        return existing

    # 기초 통계 계산
    feature_statistics = _compute_feature_statistics(df, feature_list)
    class_distribution = _compute_class_distribution(df, target_column)
    default_rate = float(df[target_column].mean()) if target_column in df.columns else 0.0

    # CSV 파일 백업
    storage_path = _save_snapshot_csv(df, snapshot_name)

    snapshot = DataSnapshot(
        snapshot_name=snapshot_name,
        data_source=data_source,
        row_count=len(df),
        feature_list=feature_list,
        default_rate=round(default_rate, 6),
        feature_statistics=feature_statistics,
        class_distribution=class_distribution,
        preprocessing_config=preprocessing_config,
        data_hash=data_hash,
        storage_path=str(storage_path) if storage_path else None,
    )
    db.add(snapshot)
    db.flush()

    # 피처별 통계 요약 저장
    _save_feature_values(db, snapshot.id, df, feature_list)

    logger.info("스냅샷 생성: %s (%d건, hash=%s...)", snapshot_name, len(df), data_hash[:16])
    return snapshot


def _compute_feature_statistics(df: pd.DataFrame, feature_list: list) -> Dict:
    """피처별 기초 통계를 계산한다."""
    stats = {}
    for col in feature_list:
        if col not in df.columns:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            stats[col] = {
                "mean": round(float(series.mean()), 6) if not series.isna().all() else None,
                "std": round(float(series.std()), 6) if not series.isna().all() else None,
                "min": round(float(series.min()), 6) if not series.isna().all() else None,
                "max": round(float(series.max()), 6) if not series.isna().all() else None,
                "null_rate": round(float(series.isna().mean()), 6),
            }
    return stats


def _compute_class_distribution(df: pd.DataFrame, target_column: str) -> Optional[Dict]:
    """클래스별 건수를 계산한다."""
    if target_column not in df.columns:
        return None
    counts = df[target_column].value_counts().to_dict()
    return {f"default_{int(k)}": int(v) for k, v in counts.items()}


def _save_snapshot_csv(df: pd.DataFrame, snapshot_name: str) -> Optional[Path]:
    """스냅샷 CSV를 파일시스템에 저장한다."""
    try:
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        path = SNAPSHOTS_DIR / f"{snapshot_name}.csv"
        df.to_csv(path, index=False)
        logger.info("스냅샷 CSV 저장: %s", path)
        return path
    except Exception as e:
        logger.warning("스냅샷 CSV 저장 실패: %s", e)
        return None


def _save_feature_values(
    db: Session,
    snapshot_id: int,
    df: pd.DataFrame,
    feature_list: list,
) -> None:
    """피처별 통계 요약을 feature_values 테이블에 저장한다."""
    for col in feature_list:
        if col not in df.columns:
            continue
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue

        null_count = int(series.isna().sum())
        null_rate = round(float(series.isna().mean()), 6)

        # NaN이 아닌 값들에 대해서만 통계 계산
        clean = series.dropna()

        fv = FeatureValue(
            snapshot_id=snapshot_id,
            feature_name=col,
            min_value=round(float(clean.min()), 6) if len(clean) > 0 else None,
            max_value=round(float(clean.max()), 6) if len(clean) > 0 else None,
            mean_value=round(float(clean.mean()), 6) if len(clean) > 0 else None,
            median_value=round(float(clean.median()), 6) if len(clean) > 0 else None,
            std_value=round(float(clean.std()), 6) if len(clean) > 1 else None,
            null_count=null_count,
            null_rate=null_rate,
        )
        db.add(fv)


def get_snapshot_by_id(db: Session, snapshot_id: int) -> Optional[DataSnapshot]:
    """스냅샷 ID로 조회한다."""
    return db.query(DataSnapshot).filter(DataSnapshot.id == snapshot_id).first()


def get_snapshot_by_name(db: Session, snapshot_name: str) -> Optional[DataSnapshot]:
    """스냅샷 이름으로 조회한다."""
    return db.query(DataSnapshot).filter(DataSnapshot.snapshot_name == snapshot_name).first()


def get_snapshot_by_hash(db: Session, data_hash: str) -> Optional[DataSnapshot]:
    """데이터 해시로 스냅샷을 조회한다."""
    return db.query(DataSnapshot).filter(DataSnapshot.data_hash == data_hash).first()


def list_snapshots(db: Session) -> List[DataSnapshot]:
    """전체 스냅샷 목록을 반환한다 (최신순)."""
    return db.query(DataSnapshot).order_by(DataSnapshot.created_at.desc()).all()


def get_feature_values(db: Session, snapshot_id: int) -> List[FeatureValue]:
    """특정 스냅샷의 피처 통계 요약을 반환한다."""
    return db.query(FeatureValue).filter(FeatureValue.snapshot_id == snapshot_id).all()
