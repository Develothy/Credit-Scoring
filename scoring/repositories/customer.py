"""
고객 마스터 리포지토리

customers 테이블에 대한 CRUD를 수행한다.
변경 시 customer_histories에 변경 전 스냅샷을 INSERT한다 (append-only).
"""

import logging
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.orm import Session

from scoring.db.models import Customer, CustomerHistory

logger = logging.getLogger(__name__)


def create_customer(
    db: Session,
    customer_id: str,
    age: int = None,
    income: float = None,
    employment_years: int = None,
    loan_amount: float = None,
    loan_term: int = None,
    credit_history_length: int = None,
    late_payment_count: int = None,
) -> Customer:
    """
    고객을 등록한다. customer_id 중복 시 IntegrityError 발생.
    """
    customer = Customer(
        customer_id=customer_id,
        age=age,
        income=income,
        employment_years=employment_years,
        loan_amount=loan_amount,
        loan_term=loan_term,
        credit_history_length=credit_history_length,
        late_payment_count=late_payment_count,
    )
    db.add(customer)
    db.flush()

    logger.info("고객 등록: customer_id=%s", customer_id)
    return customer


def get_customer_by_id(db: Session, customer_id: str) -> Optional[Customer]:
    """customer_id로 고객을 조회한다."""
    return (
        db.query(Customer)
        .filter(Customer.customer_id == customer_id)
        .first()
    )


def update_customer(
    db: Session,
    customer_id: str,
    updates: dict,
    changed_by: str = None,
    change_reason: str = None,
) -> Optional[Customer]:
    """
    고객 정보를 수정한다.
    변경 전 상태를 customer_histories에 INSERT한 뒤 customers를 UPDATE한다.
    """
    customer = get_customer_by_id(db, customer_id)
    if customer is None:
        return None

    updatable_fields = {
        "age", "income", "employment_years", "loan_amount",
        "loan_term", "credit_history_length", "late_payment_count",
        "is_active",
    }

    # 실제 변경이 있는지 확인
    has_changes = False
    for field, new_value in updates.items():
        if field in updatable_fields and getattr(customer, field, None) != new_value:
            has_changes = True
            break

    if not has_changes:
        return customer

    # 변경 전 스냅샷을 이력 테이블에 INSERT
    history = CustomerHistory(
        customer_id=customer.customer_id,
        age=customer.age,
        income=customer.income,
        employment_years=customer.employment_years,
        loan_amount=customer.loan_amount,
        loan_term=customer.loan_term,
        credit_history_length=customer.credit_history_length,
        late_payment_count=customer.late_payment_count,
        is_active=customer.is_active,
        changed_by=changed_by,
        change_reason=change_reason,
    )
    db.add(history)

    # customers 테이블 UPDATE
    for field, new_value in updates.items():
        if field in updatable_fields:
            setattr(customer, field, new_value)

    customer.updated_at = datetime.now(timezone.utc)
    db.flush()

    logger.info("고객 수정: customer_id=%s, changed_by=%s", customer_id, changed_by)
    return customer


def deactivate_customer(
    db: Session,
    customer_id: str,
    changed_by: str = None,
    change_reason: str = None,
) -> Optional[Customer]:
    """고객을 비활성화한다."""
    return update_customer(
        db, customer_id, {"is_active": False},
        changed_by=changed_by,
        change_reason=change_reason or "비활성화",
    )


def get_customers_bulk(db: Session, customer_ids: List[str]) -> List[Customer]:
    """복수 customer_id로 고객을 벌크 조회한다."""
    return (
        db.query(Customer)
        .filter(Customer.customer_id.in_(customer_ids))
        .all()
    )


def get_customer_history(
    db: Session,
    customer_id: str,
) -> List[CustomerHistory]:
    """고객의 전체 변경 이력을 시간순으로 반환한다."""
    return (
        db.query(CustomerHistory)
        .filter(CustomerHistory.customer_id == customer_id)
        .order_by(CustomerHistory.created_at.desc())
        .all()
    )
