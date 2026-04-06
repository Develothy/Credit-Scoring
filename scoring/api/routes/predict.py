"""
예측 엔드포인트 (단건 + 배치)
"""

import logging
import time
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from scoring.api.auth import verify_api_key
from scoring.api.dependencies import ModelContainer, get_db, get_model_container
from scoring.api.exceptions import BusinessError
from scoring.api.schemas import (
    BatchPredictItem,
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    PredictRequest,
    PredictResponse,
    ReasonCode,
)
from scoring.ml.predictor import predict
from scoring.repositories.prediction_log import create_prediction_log
from scoring.services.predict_service import (
    extract_features,
    generate_reason_codes,
    validate_customer_for_prediction,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/predict", response_model=PredictResponse, responses={422: {"model": ErrorResponse}})
async def predict_endpoint(
    request_body: PredictRequest,
    request: Request,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
    container: ModelContainer = Depends(get_model_container),
):
    """
    customer_id로 DB에서 피처를 조회하여 부도 확률, risk_grade, SHAP 기반 피처 기여도를 반환한다.
    API Key 인증 필수. 동의 검증 포함.
    """
    start_time = time.time()
    customer_id = request_body.customer_id

    # Step 1-4: 고객 검증 (존재, 활성, 신선도, 동의)
    customer = validate_customer_for_prediction(db, customer_id)

    # Step 5: 피처 추출
    input_dict = extract_features(customer)

    # Step 6: 예측 수행
    include_explanations = request_body.include_explanations
    try:
        result = predict(container.model, input_dict, include_explanations=include_explanations)
    except Exception as e:
        logger.error("Prediction error: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={"error": "prediction_error", "detail": str(e)},
        )

    # Step 7: Reason Code 생성 (항상 계산, _all_contributions 사용)
    all_contributions = result.get("_all_contributions", result["feature_contributions"])
    reason_codes_raw, credit_info_weights, used_credit_info = generate_reason_codes(
        all_contributions
    )
    reason_codes = [ReasonCode(**rc) for rc in reason_codes_raw]

    elapsed_ms = int((time.time() - start_time) * 1000)

    # Step 8: 이력 저장 (best-effort)
    client_ip = request.client.host if request.client else None
    masked_key = api_key[:4] + "****" if api_key and len(api_key) >= 4 else "****"
    try:
        create_prediction_log(
            db=db,
            customer_id=customer_id,
            accessed_by=masked_key,
            action_type="predict",
            model_version=container.model_version or "unknown",
            input_data=input_dict,
            probability_of_default=result["probability_of_default"],
            risk_grade=result["risk_grade"],
            feature_contributions=all_contributions,
            response_time_ms=elapsed_ms,
            client_ip=client_ip,
        )
        db.commit()
    except Exception as e:
        logger.warning("Prediction log save failed (best-effort): %s", e)
        try:
            db.rollback()
        except Exception:
            pass

    return PredictResponse(
        probability_of_default=result["probability_of_default"],
        risk_grade=result["risk_grade"],
        feature_contributions=result["feature_contributions"],
        reason_codes=reason_codes,
        credit_info_weights=credit_info_weights,
        used_credit_info=used_credit_info,
    )


@router.post("/predict/batch", response_model=BatchPredictResponse)
async def batch_predict_endpoint(
    request_body: BatchPredictRequest,
    request: Request,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
    container: ModelContainer = Depends(get_model_container),
):
    """
    복수 고객에 대한 배치 예측을 수행한다 (최대 100건).
    동의 검증은 건별로 수행한다. 벌크 DB 조회로 N+1 문제를 방지한다.
    """
    from scoring.repositories.customer import get_customers_bulk
    from scoring.repositories.consent_log import check_consents_bulk
    from scoring.config import REQUIRED_CONSENT_TYPES_FOR_PREDICT, CUSTOMER_DATA_FRESHNESS_DAYS
    from scoring.api.exceptions import (
        CustomerNotFoundError,
        CustomerInactiveError,
        StaleDataError,
        ConsentRequiredError,
    )
    from datetime import datetime, timezone, timedelta

    results = []
    success_count = 0
    failure_count = 0
    include_explanations = request_body.include_explanations

    client_ip = request.client.host if request.client else None
    masked_key = api_key[:4] + "****" if api_key and len(api_key) >= 4 else "****"

    # 벌크 고객 조회
    customers = get_customers_bulk(db, request_body.customer_ids)
    customer_map = {c.customer_id: c for c in customers}

    # 벌크 동의 조회 (N+1 문제 해결)
    consent_results = check_consents_bulk(
        db, request_body.customer_ids, REQUIRED_CONSENT_TYPES_FOR_PREDICT
    )

    for customer_id in request_body.customer_ids:
        start_time = time.time()
        try:
            # 고객 존재 확인 (벌크 조회 결과에서)
            customer = customer_map.get(customer_id)
            if customer is None:
                raise CustomerNotFoundError(customer_id)

            if not customer.is_active:
                raise CustomerInactiveError(customer_id)

            # 데이터 신선도 확인
            if customer.updated_at:
                now = datetime.now(timezone.utc)
                updated_at = customer.updated_at
                if updated_at.tzinfo is None:
                    updated_at = updated_at.replace(tzinfo=timezone.utc)
                age_days = (now - updated_at).days
                if age_days > CUSTOMER_DATA_FRESHNESS_DAYS:
                    raise StaleDataError(customer_id)

            # 건별 동의 검증 (벌크 조회 결과 활용)
            customer_consents = consent_results.get(customer_id, {})
            for consent_type in REQUIRED_CONSENT_TYPES_FOR_PREDICT:
                if not customer_consents.get(consent_type, False):
                    raise ConsentRequiredError(customer_id, consent_type)

            input_dict = extract_features(customer)
            result = predict(container.model, input_dict, include_explanations=include_explanations)

            all_contributions = result.get("_all_contributions", result["feature_contributions"])
            reason_codes_raw, credit_info_weights, used_credit_info = generate_reason_codes(
                all_contributions
            )

            elapsed_ms = int((time.time() - start_time) * 1000)

            # 배치 예측 이력 저장 (best-effort)
            try:
                create_prediction_log(
                    db=db,
                    customer_id=customer_id,
                    accessed_by=masked_key,
                    action_type="predict_batch",
                    model_version=container.model_version or "unknown",
                    input_data=input_dict,
                    probability_of_default=result["probability_of_default"],
                    risk_grade=result["risk_grade"],
                    feature_contributions=all_contributions,
                    response_time_ms=elapsed_ms,
                    client_ip=client_ip,
                )
            except Exception as log_err:
                logger.warning("Batch prediction log save failed: %s", log_err)

            results.append(BatchPredictItem(
                customer_id=customer_id,
                success=True,
                probability_of_default=result["probability_of_default"],
                risk_grade=result["risk_grade"],
                feature_contributions=result["feature_contributions"],
                reason_codes=[ReasonCode(**rc) for rc in reason_codes_raw],
                credit_info_weights=credit_info_weights,
                used_credit_info=used_credit_info,
            ))
            success_count += 1

        except BusinessError as e:
            results.append(BatchPredictItem(
                customer_id=customer_id,
                success=False,
                error=e.detail,
            ))
            failure_count += 1
        except Exception as e:
            results.append(BatchPredictItem(
                customer_id=customer_id,
                success=False,
                error=str(e),
            ))
            failure_count += 1

    # 배치 전체 커밋 (prediction_log 저장)
    try:
        db.commit()
    except Exception as e:
        logger.warning("Batch prediction log commit failed: %s", e)
        try:
            db.rollback()
        except Exception:
            pass

    return BatchPredictResponse(
        results=results,
        total=len(request_body.customer_ids),
        success_count=success_count,
        failure_count=failure_count,
    )
