"""
고객 CRUD 엔드포인트
"""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from scoring.api.auth import verify_api_key
from scoring.api.dependencies import get_db
from scoring.api.exceptions import BusinessError, CustomerNotFoundError
from scoring.api.schemas import (
    CustomerCreateRequest,
    CustomerResponse,
    CustomerUpdateRequest,
)
from scoring.repositories.customer import create_customer, get_customer_by_id, update_customer

logger = logging.getLogger(__name__)

router = APIRouter()


def _customer_to_response(customer) -> CustomerResponse:
    """Customer ORM 객체를 응답 스키마로 변환한다."""
    return CustomerResponse(
        customer_id=customer.customer_id,
        age=customer.age,
        income=customer.income,
        employment_years=customer.employment_years,
        loan_amount=customer.loan_amount,
        loan_term=customer.loan_term,
        credit_history_length=customer.credit_history_length,
        late_payment_count=customer.late_payment_count,
        is_active=customer.is_active,
        created_at=customer.created_at.isoformat() if customer.created_at else "",
        updated_at=customer.updated_at.isoformat() if customer.updated_at else "",
    )


@router.post("/customers", response_model=CustomerResponse, status_code=201)
async def create_customer_endpoint(
    request_body: CustomerCreateRequest,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """고객 마스터 데이터를 등록한다. API Key 인증 필수."""
    try:
        customer = create_customer(
            db=db,
            customer_id=request_body.customer_id,
            age=request_body.age,
            income=request_body.income,
            employment_years=request_body.employment_years,
            loan_amount=request_body.loan_amount,
            loan_term=request_body.loan_term,
            credit_history_length=request_body.credit_history_length,
            late_payment_count=request_body.late_payment_count,
        )
        db.commit()
        return _customer_to_response(customer)
    except Exception as e:
        db.rollback()
        error_msg = str(e)
        if "UNIQUE" in error_msg.upper() or "unique" in error_msg or "IntegrityError" in type(e).__name__:
            raise HTTPException(
                status_code=409,
                detail=f"고객 ID '{request_body.customer_id}'이 이미 존재합니다",
            )
        raise


@router.get("/customers/{customer_id}", response_model=CustomerResponse)
async def get_customer_endpoint(
    customer_id: str,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """고객 정보를 조회한다. API Key 인증 필수."""
    customer = get_customer_by_id(db, customer_id)
    if customer is None:
        raise CustomerNotFoundError(customer_id)
    return _customer_to_response(customer)


@router.put("/customers/{customer_id}", response_model=CustomerResponse)
async def update_customer_endpoint(
    customer_id: str,
    request_body: CustomerUpdateRequest,
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """고객 정보를 수정한다. API Key 인증 필수."""
    try:
        updates = {k: v for k, v in request_body.model_dump().items() if v is not None}
        if not updates:
            raise HTTPException(status_code=422, detail="수정할 필드가 없습니다")
        customer = update_customer(db, customer_id, updates)
        if customer is None:
            raise CustomerNotFoundError(customer_id)
        db.commit()
        return _customer_to_response(customer)
    except (BusinessError, HTTPException):
        raise
    except Exception:
        db.rollback()
        raise
