"""Add CHECK constraints to customers table

Revision ID: 003
Revises: 002
Create Date: 2026-04-06
"""

from alembic import op

# revision identifiers
revision = "003"
down_revision = "002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """customers 테이블에 CHECK 제약조건을 추가한다."""
    # PostgreSQL에서만 CHECK 제약조건 추가
    # SQLite는 ALTER TABLE ADD CONSTRAINT를 지원하지 않으므로
    # bind를 확인하여 PostgreSQL에서만 실행
    conn = op.get_bind()
    if conn.dialect.name == "postgresql":
        op.create_check_constraint(
            "ck_customers_age_range",
            "customers",
            "age >= 18 AND age <= 100",
        )
        op.create_check_constraint(
            "ck_customers_income_positive",
            "customers",
            "income > 0",
        )
        op.create_check_constraint(
            "ck_customers_loan_amount_positive",
            "customers",
            "loan_amount > 0",
        )
        op.create_check_constraint(
            "ck_customers_loan_term_positive",
            "customers",
            "loan_term >= 1",
        )
        op.create_check_constraint(
            "ck_customers_employment_years_nonneg",
            "customers",
            "employment_years >= 0",
        )
        op.create_check_constraint(
            "ck_customers_credit_history_nonneg",
            "customers",
            "credit_history_length >= 0",
        )
        op.create_check_constraint(
            "ck_customers_late_payment_nonneg",
            "customers",
            "late_payment_count >= 0",
        )

        # consent_logs 복합 인덱스 추가
        op.create_index(
            "idx_consent_logs_customer_type_id_desc",
            "consent_logs",
            ["customer_id", "consent_type", op.inline_literal("id DESC")],
        )


def downgrade() -> None:
    """CHECK 제약조건을 제거한다."""
    conn = op.get_bind()
    if conn.dialect.name == "postgresql":
        op.drop_constraint("ck_customers_age_range", "customers")
        op.drop_constraint("ck_customers_income_positive", "customers")
        op.drop_constraint("ck_customers_loan_amount_positive", "customers")
        op.drop_constraint("ck_customers_loan_term_positive", "customers")
        op.drop_constraint("ck_customers_employment_years_nonneg", "customers")
        op.drop_constraint("ck_customers_credit_history_nonneg", "customers")
        op.drop_constraint("ck_customers_late_payment_nonneg", "customers")
        op.drop_index("idx_consent_logs_customer_type_id_desc", "consent_logs")
