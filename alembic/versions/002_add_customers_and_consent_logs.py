"""Add customers and consent_logs tables

Revision ID: 002
Revises: 001
Create Date: 2026-04-05
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "002"
down_revision = "001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """customers + consent_logs 테이블 생성, append-only TRIGGER."""

    # 1. customers 테이블
    op.create_table(
        "customers",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("customer_id", sa.String(50), nullable=False),
        sa.Column("age", sa.Integer(), nullable=True),
        sa.Column("income", sa.Float(), nullable=True),
        sa.Column("employment_years", sa.Integer(), nullable=True),
        sa.Column("loan_amount", sa.Float(), nullable=True),
        sa.Column("loan_term", sa.Integer(), nullable=True),
        sa.Column("credit_history_length", sa.Integer(), nullable=True),
        sa.Column("late_payment_count", sa.Integer(), nullable=True),
        sa.Column("extra_data", postgresql.JSONB(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("customer_id"),
    )
    op.create_index("idx_customers_customer_id", "customers", ["customer_id"])
    op.create_index("idx_customers_created_at", "customers", ["created_at"])

    # 2. customer_histories 테이블 (append-only)
    op.create_table(
        "customer_histories",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("customer_id", sa.String(50), nullable=False),
        sa.Column("age", sa.Integer(), nullable=True),
        sa.Column("income", sa.Float(), nullable=True),
        sa.Column("employment_years", sa.Integer(), nullable=True),
        sa.Column("loan_amount", sa.Float(), nullable=True),
        sa.Column("loan_term", sa.Integer(), nullable=True),
        sa.Column("credit_history_length", sa.Integer(), nullable=True),
        sa.Column("late_payment_count", sa.Integer(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("changed_by", sa.String(100), nullable=True),
        sa.Column("change_reason", sa.String(200), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_customer_histories_customer_id", "customer_histories", ["customer_id"])
    op.create_index("idx_customer_histories_created_at", "customer_histories", ["created_at"])

    # 3. consent_logs 테이블
    op.create_table(
        "consent_logs",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("customer_id", sa.String(50), nullable=False),
        sa.Column("consent_type", sa.String(50), nullable=False),
        sa.Column("consented", sa.Boolean(), nullable=False),
        sa.Column("consented_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("channel", sa.String(30), nullable=False),
        sa.Column("consent_version", sa.String(20), nullable=True),
        sa.Column("ip_address", sa.String(45), nullable=True),
        sa.Column("registered_by", sa.String(100), nullable=True),
        sa.Column("evidence_ref", sa.String(500), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_consent_logs_customer_id", "consent_logs", ["customer_id"])
    op.create_index("idx_consent_logs_customer_type", "consent_logs", ["customer_id", "consent_type"])
    op.create_index("idx_consent_logs_consented_at", "consent_logs", ["consented_at"])
    op.create_index("idx_consent_logs_created_at", "consent_logs", ["created_at"])

    # 3. consent_logs append-only TRIGGER
    op.execute("""
        CREATE OR REPLACE FUNCTION prevent_consent_log_modification()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION 'consent_logs 테이블은 수정/삭제가 금지됩니다 (append-only 정책)';
            RETURN NULL;
        END;
        $$ LANGUAGE plpgsql
    """)

    op.execute("""
        CREATE TRIGGER trg_consent_logs_no_update
            BEFORE UPDATE OR DELETE ON consent_logs
            FOR EACH ROW
            EXECUTE FUNCTION prevent_consent_log_modification()
    """)


def downgrade() -> None:
    """customers + consent_logs 테이블 삭제."""
    # TRIGGER 삭제
    op.execute("DROP TRIGGER IF EXISTS trg_consent_logs_no_update ON consent_logs")
    op.execute("DROP FUNCTION IF EXISTS prevent_consent_log_modification()")

    op.drop_table("consent_logs")
    op.drop_table("customer_histories")
    op.drop_table("customers")
