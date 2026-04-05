"""Initial schema - 전체 테이블 생성 + TRIGGER + partial unique index

Revision ID: 001
Revises:
Create Date: 2026-04-05
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """전체 테이블 생성, TRIGGER, partial unique index, 파티셔닝 설정."""

    # 1. feature_definitions
    op.create_table(
        "feature_definitions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("feature_name", sa.String(100), nullable=False),
        sa.Column("feature_type", sa.String(20), nullable=False),
        sa.Column("data_type", sa.String(20), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("derivation_logic", sa.Text(), nullable=True),
        sa.Column("fss_category", sa.String(50), nullable=True),
        sa.Column("validation_rule", postgresql.JSONB(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("feature_name"),
    )
    op.create_index("idx_feature_definitions_name", "feature_definitions", ["feature_name"])
    op.create_index("idx_feature_definitions_type", "feature_definitions", ["feature_type"])

    # CHECK 제약조건
    op.execute(
        "ALTER TABLE feature_definitions ADD CONSTRAINT chk_feature_type "
        "CHECK (feature_type IN ('raw', 'derived'))"
    )

    # 2. data_snapshots
    op.create_table(
        "data_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("snapshot_name", sa.String(100), nullable=False),
        sa.Column("data_source", sa.String(200), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("feature_list", postgresql.JSONB(), nullable=False),
        sa.Column("default_rate", sa.Float(), nullable=False),
        sa.Column("feature_statistics", postgresql.JSONB(), nullable=True),
        sa.Column("class_distribution", postgresql.JSONB(), nullable=True),
        sa.Column("preprocessing_config", postgresql.JSONB(), nullable=True),
        sa.Column("data_hash", sa.String(64), nullable=False),
        sa.Column("storage_path", sa.String(500), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("snapshot_name"),
    )
    op.create_index("idx_data_snapshots_name", "data_snapshots", ["snapshot_name"])
    op.create_index("idx_data_snapshots_created_at", "data_snapshots", ["created_at"])

    # 3. feature_values
    op.create_table(
        "feature_values",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("snapshot_id", sa.Integer(), nullable=False),
        sa.Column("feature_name", sa.String(100), nullable=False),
        sa.Column("min_value", sa.Float(), nullable=True),
        sa.Column("max_value", sa.Float(), nullable=True),
        sa.Column("mean_value", sa.Float(), nullable=True),
        sa.Column("median_value", sa.Float(), nullable=True),
        sa.Column("std_value", sa.Float(), nullable=True),
        sa.Column("null_count", sa.Integer(), nullable=True),
        sa.Column("null_rate", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["snapshot_id"], ["data_snapshots.id"]),
    )
    op.create_index("idx_feature_values_snapshot", "feature_values", ["snapshot_id"])
    op.create_index("idx_feature_values_snapshot_feature", "feature_values", ["snapshot_id", "feature_name"])

    # 4. model_registry
    op.create_table(
        "model_registry",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("version", sa.String(20), nullable=False),
        sa.Column("algorithm", sa.String(50), nullable=False),
        sa.Column("hyperparameters", postgresql.JSONB(), nullable=False),
        sa.Column("features", postgresql.JSONB(), nullable=False),
        sa.Column("metrics", postgresql.JSONB(), nullable=False),
        sa.Column("feature_importance", postgresql.JSONB(), nullable=True),
        sa.Column("model_file_path", sa.String(500), nullable=False),
        sa.Column("clip_bounds", postgresql.JSONB(), nullable=True),
        sa.Column("snapshot_id", sa.Integer(), nullable=True),
        sa.Column("data_count", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("status", sa.String(20), nullable=False, server_default="trained"),
        sa.Column("trained_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("version"),
        sa.ForeignKeyConstraint(["snapshot_id"], ["data_snapshots.id"]),
    )
    op.create_index("idx_model_registry_version", "model_registry", ["version"])

    # Partial Unique Index: is_active=TRUE가 최대 1개만 존재하도록 강제
    op.execute(
        "CREATE UNIQUE INDEX idx_model_registry_single_active "
        "ON model_registry (is_active) WHERE is_active = TRUE"
    )

    # CHECK 제약조건
    op.execute(
        "ALTER TABLE model_registry ADD CONSTRAINT chk_model_status "
        "CHECK (status IN ('trained', 'active', 'archived', 'failed'))"
    )

    # 5. prediction_logs (월별 파티셔닝)
    # PostgreSQL에서 파티션 테이블 생성
    op.execute("""
        CREATE TABLE prediction_logs (
            id BIGSERIAL,
            request_id UUID NOT NULL DEFAULT gen_random_uuid(),
            customer_id VARCHAR(50),
            accessed_by VARCHAR(100) NOT NULL,
            action_type VARCHAR(20) NOT NULL DEFAULT 'predict',
            model_version VARCHAR(20) NOT NULL,
            input_data JSONB NOT NULL,
            probability_of_default DOUBLE PRECISION NOT NULL,
            risk_grade VARCHAR(20) NOT NULL,
            feature_contributions JSONB NOT NULL,
            response_time_ms INTEGER NOT NULL,
            client_ip VARCHAR(45),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (id, created_at)
        ) PARTITION BY RANGE (created_at)
    """)

    # 기본 파티션 (2026년 월별)
    for month in range(1, 13):
        next_month = month + 1
        year = 2026
        next_year = 2026
        if next_month > 12:
            next_month = 1
            next_year = 2027
        op.execute(f"""
            CREATE TABLE prediction_logs_{year}_{month:02d}
            PARTITION OF prediction_logs
            FOR VALUES FROM ('{year}-{month:02d}-01') TO ('{next_year}-{next_month:02d}-01')
        """)

    # 2027년 기본 파티션 (안전장치)
    op.execute("""
        CREATE TABLE prediction_logs_default
        PARTITION OF prediction_logs DEFAULT
    """)

    # 인덱스
    op.execute("CREATE INDEX idx_prediction_logs_created_at ON prediction_logs (created_at)")
    op.execute("CREATE INDEX idx_prediction_logs_request_id ON prediction_logs (request_id)")
    op.execute("CREATE INDEX idx_prediction_logs_model_version ON prediction_logs (model_version)")
    op.execute("CREATE INDEX idx_prediction_logs_customer_id ON prediction_logs (customer_id)")
    op.execute("CREATE INDEX idx_prediction_logs_accessed_by ON prediction_logs (accessed_by)")

    # append-only TRIGGER: UPDATE/DELETE 차단
    op.execute("""
        CREATE OR REPLACE FUNCTION prevent_prediction_log_modification()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION 'prediction_logs 테이블은 수정/삭제가 금지됩니다 (append-only 정책)';
            RETURN NULL;
        END;
        $$ LANGUAGE plpgsql
    """)

    op.execute("""
        CREATE TRIGGER trg_prediction_logs_no_update
            BEFORE UPDATE OR DELETE ON prediction_logs
            FOR EACH ROW
            EXECUTE FUNCTION prevent_prediction_log_modification()
    """)

    # 6. feature_change_logs
    op.create_table(
        "feature_change_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("feature_name", sa.String(100), nullable=False),
        sa.Column("change_type", sa.String(20), nullable=False),
        sa.Column("old_value", postgresql.JSONB(), nullable=True),
        sa.Column("new_value", postgresql.JSONB(), nullable=True),
        sa.Column("changed_by", sa.String(100), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_feature_change_logs_feature", "feature_change_logs", ["feature_name"])
    op.create_index("idx_feature_change_logs_created_at", "feature_change_logs", ["created_at"])

    # CHECK 제약조건
    op.execute(
        "ALTER TABLE feature_change_logs ADD CONSTRAINT chk_change_type "
        "CHECK (change_type IN ('created', 'updated', 'deactivated'))"
    )


def downgrade() -> None:
    """전체 테이블 삭제."""
    # TRIGGER 삭제
    op.execute("DROP TRIGGER IF EXISTS trg_prediction_logs_no_update ON prediction_logs")
    op.execute("DROP FUNCTION IF EXISTS prevent_prediction_log_modification()")

    op.drop_table("feature_change_logs")
    op.execute("DROP TABLE IF EXISTS prediction_logs CASCADE")
    op.drop_table("model_registry")
    op.drop_table("feature_values")
    op.drop_table("data_snapshots")
    op.drop_table("feature_definitions")
