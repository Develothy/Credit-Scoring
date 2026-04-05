"""
모델 버전관리 서비스

버전 부여, 활성 모델 전환(롤백), 모델 파일 관리 등
비즈니스 로직을 담당한다.
"""

import json
import logging
import pickle
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sqlalchemy.orm import Session

from scoring.config import (
    LGBM_PARAMS,
    METADATA_PATH,
    MODEL_DIR,
    MODEL_PATH,
    MODEL_VERSIONS_DIR,
)
from scoring.repositories import model_registry as registry_repo
from scoring.repositories import snapshot as snapshot_repo

logger = logging.getLogger(__name__)


def register_trained_model(
    db: Session,
    model: Any,
    metrics: Dict[str, Any],
    df: "pd.DataFrame" = None,
    data_source: str = "synthetic",
    clip_bounds: dict = None,
) -> str:
    """
    학습 완료된 모델을 등록한다.

    1. 자동 버전 부여
    2. 모델 파일 저장 (model/versions/{version}/)
    3. 메타데이터 JSON + DB 저장
    4. 데이터 스냅샷 생성/연결
    5. 활성화

    Args:
        db: DB 세션
        model: 학습된 모델 객체
        metrics: 평가 지표
        df: 학습 데이터 (스냅샷용, 옵션)
        data_source: 데이터 출처
        clip_bounds: 전처리 클리핑 범위

    Returns:
        부여된 버전 문자열 (예: "v1")
    """
    import pandas as pd

    version = registry_repo.get_next_version(db)
    trained_at = datetime.now(timezone.utc)

    # 버전 디렉토리 생성 및 모델 파일 저장
    version_dir = MODEL_VERSIONS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)

    model_file_path = version_dir / "model.pkl"
    metadata_file_path = version_dir / "model_metadata.json"

    # Pipeline dict로 저장
    pipeline = {
        "model": model,
        "clip_bounds": clip_bounds,
    }
    with open(model_file_path, "wb") as f:
        pickle.dump(pipeline, f)

    # 메타데이터 JSON 저장
    metadata = {
        "version": version,
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "data_count": metrics.get("data_count", 0),
        "algorithm": "LightGBM",
        "hyperparameters": {k: v for k, v in LGBM_PARAMS.items() if k != "verbose"},
        "features": metrics.get("features", []),
        "metrics": {
            k: v for k, v in metrics.items()
            if k not in ("feature_importance", "data_count", "features")
        },
        "feature_importance": metrics.get("feature_importance", {}),
    }
    with open(metadata_file_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # 데이터 스냅샷 생성
    snapshot_id = None
    if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
        snapshot_name = f"snapshot_{trained_at.strftime('%Y%m%d_%H%M%S')}_{version}"
        snapshot = snapshot_repo.create_snapshot(
            db=db,
            df=df,
            snapshot_name=snapshot_name,
            data_source=data_source,
            feature_list=metrics.get("features", []),
            preprocessing_config={"clip_bounds": clip_bounds} if clip_bounds else None,
        )
        snapshot_id = snapshot.id

    # DB에 모델 등록
    model_metrics = {
        k: v for k, v in metrics.items()
        if k not in ("feature_importance", "data_count", "features")
    }

    registry_repo.register_model(
        db=db,
        version=version,
        algorithm="LightGBM",
        hyperparameters={k: v for k, v in LGBM_PARAMS.items() if k != "verbose"},
        features=metrics.get("features", []),
        metrics=model_metrics,
        feature_importance=metrics.get("feature_importance", {}),
        model_file_path=str(model_file_path),
        clip_bounds=clip_bounds,
        snapshot_id=snapshot_id,
        data_count=metrics.get("data_count", 0),
        trained_at=trained_at,
    )

    # 활성화
    registry_repo.activate_model(db, version)
    db.commit()

    # 서빙 모델 복사
    _copy_to_serving(version_dir)

    logger.info("모델 등록 및 활성화 완료: %s", version)
    return version


def activate_model_version(
    db: Session,
    version: str,
) -> Tuple[bool, str]:
    """
    특정 버전의 모델을 서빙 모델로 전환(롤백)한다.

    원자적 수행 단계:
    1. DB에서 is_active 플래그 전환
    2. 해당 버전의 모델 파일 로드
    3. clip_bounds 재로드
    4. Preprocessor 재설정
    5. 서빙 모델 복사

    Args:
        db: DB 세션
        version: 활성화할 버전

    Returns:
        (성공 여부, 메시지) 튜플
    """
    from scoring.ml.preprocessor import set_clip_bounds

    model_record = registry_repo.get_model_by_version(db, version)
    if not model_record:
        return False, f"모델 버전 '{version}'를 찾을 수 없습니다"

    version_dir = MODEL_VERSIONS_DIR / version
    model_file = version_dir / "model.pkl"

    if not model_file.exists():
        return False, f"모델 파일을 찾을 수 없습니다: {model_file}"

    # 롤백 시 복원할 이전 clip_bounds 백업
    from scoring.ml.preprocessor import get_clip_bounds
    prev_clip_bounds = get_clip_bounds()

    try:
        # 1. DB 활성화
        activated = registry_repo.activate_model(db, version)
        if not activated:
            return False, f"모델 활성화 실패: {version}"

        # 2-3. 모델 파일 로드 및 clip_bounds 추출
        with open(model_file, "rb") as f:
            pipeline = pickle.load(f)

        if isinstance(pipeline, dict):
            clip_bounds = pipeline.get("clip_bounds")
        else:
            clip_bounds = model_record.clip_bounds

        # 4. Preprocessor에 clip_bounds 재설정
        set_clip_bounds(clip_bounds)

        # 5. 서빙 모델 복사 (파일 복사 실패 시 DB 롤백 보장)
        try:
            _copy_to_serving(version_dir)
        except Exception as copy_err:
            db.rollback()
            set_clip_bounds(prev_clip_bounds)
            logger.error("서빙 모델 복사 실패로 롤백: %s", copy_err)
            return False, f"서빙 모델 복사 실패: {str(copy_err)}"

        db.commit()
        logger.info("모델 활성화 완료: %s (clip_bounds %s)", version, "재로드됨" if clip_bounds else "없음")
        return True, f"모델 '{version}' 활성화 성공"

    except Exception as e:
        db.rollback()
        set_clip_bounds(prev_clip_bounds)
        logger.error("모델 활성화 중 오류: %s", e, exc_info=True)
        return False, f"모델 활성화 중 오류: {str(e)}"


def _copy_to_serving(version_dir: Path) -> None:
    """버전 디렉토리의 모델 파일을 서빙 경로로 복사한다."""
    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        src_model = version_dir / "model.pkl"
        src_metadata = version_dir / "model_metadata.json"

        if src_model.exists():
            shutil.copy2(src_model, MODEL_PATH)
        if src_metadata.exists():
            shutil.copy2(src_metadata, METADATA_PATH)

        logger.info("서빙 모델 복사 완료: %s -> %s", version_dir, MODEL_DIR)
    except Exception as e:
        logger.error("서빙 모델 복사 실패: %s", e)
        raise


def get_model_list(db: Session) -> list:
    """모델 버전 목록을 반환한다."""
    models = registry_repo.list_models(db)
    return [
        {
            "version": m.version,
            "status": m.status,
            "is_active": m.is_active,
            "algorithm": m.algorithm,
            "metrics": m.metrics,
            "data_count": m.data_count,
            "trained_at": m.trained_at.isoformat() if m.trained_at else None,
            "activated_at": m.activated_at.isoformat() if m.activated_at else None,
        }
        for m in models
    ]


def get_model_detail(db: Session, version: str) -> Optional[dict]:
    """특정 버전의 상세 정보를 반환한다."""
    m = registry_repo.get_model_by_version(db, version)
    if not m:
        return None
    return {
        "version": m.version,
        "status": m.status,
        "is_active": m.is_active,
        "algorithm": m.algorithm,
        "hyperparameters": m.hyperparameters,
        "features": m.features,
        "metrics": m.metrics,
        "feature_importance": m.feature_importance,
        "model_file_path": m.model_file_path,
        "clip_bounds": m.clip_bounds,
        "snapshot_id": m.snapshot_id,
        "data_count": m.data_count,
        "trained_at": m.trained_at.isoformat() if m.trained_at else None,
        "activated_at": m.activated_at.isoformat() if m.activated_at else None,
    }
