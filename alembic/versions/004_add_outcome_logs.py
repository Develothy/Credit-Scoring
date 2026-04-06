"""Add outcome_logs table for backtesting

Revision ID: 004
Revises: 003
Create Date: 2026-04-06
"""

from alembic import op
import sqlalchemy as sa

revision = "004"
down_revision = "003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """outcome_logs 테이블 생성."""

    op.create_table(
        "outcome_logs",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("prediction_log_id", sa.BigInteger(), nullable=True),
        sa.Column("customer_id", sa.String(50), nullable=False),
        sa.Column("model_version", sa.String(50), nullable=False),
        sa.Column("predicted_pd", sa.Float(), nullable=False),
        sa.Column("predicted_grade", sa.String(20), nullable=False),
        sa.Column("actual_default", sa.Boolean(), nullable=False),
        sa.Column("prediction_date", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observation_date", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observation_period", sa.String(10), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "prediction_log_id", "observation_period",
            name="uq_outcome_prediction_period",
        ),
    )

    # FK는 prediction_logs가 파티션 테이블이므로 raw SQL로 처리
    # (파티션 테이블에 대한 FK는 PostgreSQL 12+에서 지원)
    op.execute(
        "ALTER TABLE outcome_logs "
        "ADD CONSTRAINT fk_outcome_prediction_log "
        "FOREIGN KEY (prediction_log_id) REFERENCES prediction_logs(id)"
    )

    # CHECK 제약조건
    op.execute(
        "ALTER TABLE outcome_logs ADD CONSTRAINT chk_observation_period "
        "CHECK (observation_period IN ('3m', '6m', '12m'))"
    )

    # 인덱스
    op.create_index("idx_outcome_logs_customer_id", "outcome_logs", ["customer_id"])
    op.create_index("idx_outcome_logs_model_version", "outcome_logs", ["model_version"])
    op.create_index("idx_outcome_logs_observation_period", "outcome_logs", ["observation_period"])
    op.create_index("idx_outcome_logs_created_at", "outcome_logs", ["created_at"])


def downgrade() -> None:
    """outcome_logs 테이블 삭제."""
    op.drop_table("outcome_logs")
