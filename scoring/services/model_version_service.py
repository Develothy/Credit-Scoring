"""
모델 버전관리 서비스

버전 부여, 활성 모델 전환(롤백), 모델 파일 관리 등
비즈니스 로직을 담당한다.

모델 배포 게이트:
- ModelValidator를 호출하여 품질 기준을 검증한다.
- 기준 미달 모델은 status="failed"로 등록하되 활성화하지 않는다.
- force=True 옵션으로 강제 배포 가능 (감사 로그 기록).
"""

import json
import logging
import pickle
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sqlalchemy.orm import Session

import scoring.config as _config
from scoring.config import (
    LGBM_PARAMS,
)
from scoring.ml.validator import ModelValidator, ValidationResult
from scoring.repositories import model_registry as registry_repo
from scoring.repositories import snapshot as snapshot_repo

logger = logging.getLogger(__name__)

# 모듈 레벨 validator 인스턴스
_validator = ModelValidator()


class ModelQualityError(Exception):
    """모델 품질 기준 미달 시 발생하는 예외."""

    def __init__(self, validation_result: ValidationResult):
        self.validation_result = validation_result
        errors_str = "; ".join(validation_result.errors)
        super().__init__(f"Model quality gate failed: {errors_str}")


def register_trained_model(
    db: Session,
    model: Any,
    metrics: Dict[str, Any],
    df: "pd.DataFrame" = None,
    data_source: str = "synthetic",
    clip_bounds: dict = None,
    force: bool = False,
    strict: bool = True,
) -> str:
    """
    학습 완료된 모델을 등록한다.

    1. 모델 검증 (validator)
    2. 자동 버전 부여
    3. 모델 파일 저장 (model/versions/{version}/)
    4. 메타데이터 JSON + DB 저장
    5. 데이터 스냅샷 생성/연결
    6. 검증 통과 시 활성화, 실패 시 status="failed"

    Args:
        db: DB 세션
        model: 학습된 모델 객체
        metrics: 평가 지표
        df: 학습 데이터 (스냅샷용, 옵션)
        data_source: 데이터 출처
        clip_bounds: 전처리 클리핑 범위
        force: True이면 품질 미달이어도 배포 (감사 로그 기록)
        strict: True이면 프로덕션 기준, False이면 PoC 모드

    Returns:
        부여된 버전 문자열 (예: "v1")

    Raises:
        ModelQualityError: 품질 기준 미달이고 force=False인 경우
    """
    import pandas as pd

    # Step 0: 모델 검증
    validation_result = _validator.validate_model(
        metrics=metrics,
        data_count=metrics.get("data_count"),
        default_count=metrics.get("default_count"),
        strict=strict,
    )

    version = registry_repo.get_next_version(db)
    trained_at = datetime.now(timezone.utc)

    # 버전 디렉토리 생성 및 모델 파일 저장
    version_dir = _config.MODEL_VERSIONS_DIR / version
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

    # 모델 파일 해시 계산
    model_hash = _compute_file_hash(model_file_path)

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
            if k not in ("feature_importance", "data_count", "features", "default_count")
        },
        "feature_importance": metrics.get("feature_importance", {}),
        "model_hash": model_hash,
        "validation_result": {
            "passed": validation_result.passed,
            "errors": validation_result.errors,
            "warnings": validation_result.warnings,
        },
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

    # 검증 결과에 따라 status 결정
    if validation_result.passed:
        status = "trained"
    elif force:
        status = "trained"
        logger.warning(
            "FORCED DEPLOYMENT: Model %s failed validation but force=True. "
            "Errors: %s", version, validation_result.errors
        )
    else:
        status = "failed"

    # DB에 모델 등록
    model_metrics = {
        k: v for k, v in metrics.items()
        if k not in ("feature_importance", "data_count", "features", "default_count")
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

    if status == "failed":
        # 검증 실패: status를 failed로 변경하고 활성화하지 않음
        model_record = registry_repo.get_model_by_version(db, version)
        if model_record:
            model_record.status = "failed"
        db.commit()
        raise ModelQualityError(validation_result)

    # 활성화
    registry_repo.activate_model(db, version)
    db.commit()

    # 서빙 모델 복사
    _copy_to_serving(version_dir)

    logger.info("Model registered and activated: %s", version)
    return version


def activate_model_version(
    db: Session,
    version: str,
) -> Tuple[bool, str]:
    """
    특정 버전의 모델을 서빙 모델로 전환(롤백)한다.
    """
    from scoring.ml.preprocessor import set_clip_bounds

    model_record = registry_repo.get_model_by_version(db, version)
    if not model_record:
        return False, f"Model version '{version}' not found"

    version_dir = _config.MODEL_VERSIONS_DIR / version
    model_file = version_dir / "model.pkl"

    if not model_file.exists():
        return False, f"Model file not found: {model_file}"

    from scoring.ml.preprocessor import get_clip_bounds
    prev_clip_bounds = get_clip_bounds()

    try:
        activated = registry_repo.activate_model(db, version)
        if not activated:
            return False, f"Model activation failed: {version}"

        with open(model_file, "rb") as f:
            pipeline = pickle.load(f)

        if isinstance(pipeline, dict):
            clip_bounds = pipeline.get("clip_bounds")
        else:
            clip_bounds = model_record.clip_bounds

        set_clip_bounds(clip_bounds)

        try:
            _copy_to_serving(version_dir)
        except Exception as copy_err:
            db.rollback()
            set_clip_bounds(prev_clip_bounds)
            logger.error("Serving model copy failed, rolling back: %s", copy_err)
            return False, f"Serving model copy failed: {str(copy_err)}"

        db.commit()
        logger.info("Model activated: %s (clip_bounds %s)",
                     version, "reloaded" if clip_bounds else "none")
        return True, f"Model '{version}' activated"

    except Exception as e:
        db.rollback()
        set_clip_bounds(prev_clip_bounds)
        logger.error("Model activation error: %s", e, exc_info=True)
        return False, f"Model activation error: {str(e)}"


def _copy_to_serving(version_dir: Path) -> None:
    """버전 디렉토리의 모델 파일을 서빙 경로로 복사한다."""
    try:
        _config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        src_model = version_dir / "model.pkl"
        src_metadata = version_dir / "model_metadata.json"

        if src_model.exists():
            shutil.copy2(src_model, _config.MODEL_PATH)
        if src_metadata.exists():
            shutil.copy2(src_metadata, _config.METADATA_PATH)

        logger.info("Serving model copied: %s -> %s", version_dir, _config.MODEL_DIR)
    except Exception as e:
        logger.error("Serving model copy failed: %s", e)
        raise


def _compute_file_hash(path: Path) -> str:
    """파일의 SHA-256 해시를 계산한다. (하위 호환 래퍼)"""
    from scoring.utils import compute_file_hash
    return compute_file_hash(path)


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
