"""
모델 버전 관리 엔드포인트
"""

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

import scoring.config as _config
from scoring.api.auth import verify_api_key
from scoring.api.dependencies import ModelContainer, get_db, get_model_container
from scoring.api.schemas import ModelSummary
from scoring.ml.predictor import load_metadata, load_model
from scoring.services.model_version_service import (
    activate_model_version,
    get_model_detail as get_detail,
    get_model_list,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/models", response_model=List[ModelSummary])
async def list_models(
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """등록된 모델 버전 목록을 조회한다."""
    models = get_model_list(db)
    return models


@router.get("/models/{version}")
async def get_model_detail_endpoint(
    version: str,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """특정 버전의 상세 정보를 조회한다."""
    detail = get_detail(db, version)
    if not detail:
        raise HTTPException(status_code=404, detail=f"모델 버전 '{version}'을 찾을 수 없습니다")
    return detail


@router.post("/models/{version}/activate")
async def activate_model(
    version: str,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
    container: ModelContainer = Depends(get_model_container),
):
    """특정 버전의 모델을 서빙 모델로 전환(롤백)한다."""
    success, message = activate_model_version(db, version)
    if not success:
        raise HTTPException(status_code=400, detail=message)

    # 모델 재로드
    container.model = load_model(str(_config.MODEL_PATH))
    container.metadata = load_metadata(str(_config.METADATA_PATH))
    container.model_version = version

    return {"message": message, "version": version}
