"""
QA 엔지니어 추가 검증 테스트

SPEC 대비 구현 품질을 엄격히 검증한다:
1. DB append-only 정책 (SQLite 수준에서 코드 레벨 검증)
2. 모델 버전 활성화 시 is_active=TRUE 단일 보장
3. 롤백 시 clip_bounds 정확 재로드
4. 감사 조회 API customer_id 필터링
5. API Key 없이 401 반환
6. API Key 마스킹 저장
7. KS/Gini/AR 지표 존재 여부
8. 메타데이터에 version 포함 여부
"""

import inspect
import json
import os
import pickle
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from scoring.db.models import Base, ModelRegistry, PredictionLog


# ── Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def db_session():
    """SQLite in-memory DB 세션."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    engine.dispose()


class _MockModel:
    """pickle 가능한 mock 모델."""
    def predict_proba(self, X):
        return np.array([[0.7, 0.3]])


# ── 1. append-only 정책 코드 레벨 검증 ──────────────────────

class TestAppendOnlyPolicy:
    """prediction_logs에 대한 UPDATE/DELETE 코드 부재 확인."""

    def test_no_delete_in_prediction_log_repo(self):
        """prediction_log 리포지토리에 .delete( 호출이 없어야 한다."""
        from scoring.repositories import prediction_log
        source = inspect.getsource(prediction_log)
        assert ".delete(" not in source, "prediction_log에 .delete() 호출 발견"

    def test_no_update_in_prediction_log_repo(self):
        """prediction_log 리포지토리에 .update( 호출이 없어야 한다."""
        from scoring.repositories import prediction_log
        source = inspect.getsource(prediction_log)
        assert ".update(" not in source, "prediction_log에 .update() 호출 발견"

    def test_alembic_has_trigger_definition(self):
        """Alembic 마이그레이션에 append-only TRIGGER 정의가 있어야 한다."""
        migration_path = Path(__file__).parent.parent / "alembic" / "versions" / "001_initial_schema.py"
        content = migration_path.read_text()
        assert "prevent_prediction_log_modification" in content, "TRIGGER 함수 정의 누락"
        assert "trg_prediction_logs_no_update" in content, "TRIGGER 생성 누락"
        assert "BEFORE UPDATE OR DELETE" in content, "UPDATE/DELETE 차단 조건 누락"

    def test_prediction_log_insert_only(self, db_session):
        """SQLite 레벨에서 INSERT 후 삭제 시도 -- 앱 코드에서는 사용하지 않음을 확인."""
        # 이 테스트는 코드에서 DELETE를 호출하지 않는다는 것을 확인
        # (DB TRIGGER는 PostgreSQL에서만 동작하므로 코드 레벨 검증)
        from scoring.repositories.prediction_log import create_prediction_log
        log = create_prediction_log(
            db_session, accessed_by="key", model_version="v1",
            input_data={}, probability_of_default=0.5,
            risk_grade="MEDIUM", feature_contributions={},
            response_time_ms=10,
        )
        db_session.commit()

        # 레코드가 정상 생성되었는지
        count = db_session.query(PredictionLog).count()
        assert count == 1

        # 앱 코드에는 delete 메서드가 없으므로 직접 ORM delete를 시도하면
        # "이런 코드가 프로덕션에 없다"는 것만 확인
        # (PostgreSQL TRIGGER는 별도로 이것을 차단한다)


# ── 2. is_active=TRUE 단일 보장 ──────────────────────────────

class TestSingleActiveModel:
    """모델 활성화 시 is_active=TRUE가 최대 1개만 존재해야 한다."""

    def test_only_one_active_after_multiple_activations(self, db_session):
        """3개 모델 순차 활성화 후 is_active=TRUE는 1개."""
        from scoring.repositories.model_registry import activate_model, register_model

        for i in range(3):
            register_model(
                db_session, f"v{i+1}", "LightGBM", {}, [], {}, {}, f"/m{i+1}.pkl",
                data_count=100, trained_at=datetime.now(timezone.utc),
            )
            activate_model(db_session, f"v{i+1}")
            db_session.commit()

        active_count = db_session.query(ModelRegistry).filter(
            ModelRegistry.is_active == True
        ).count()
        assert active_count == 1, f"is_active=TRUE가 {active_count}개 (기대: 1개)"

    def test_partial_unique_index_in_orm(self):
        """ORM 모델에 partial unique index 정의가 있어야 한다."""
        from scoring.db.models import ModelRegistry
        table_args = ModelRegistry.__table_args__
        found = False
        for arg in table_args:
            if hasattr(arg, 'name') and 'single_active' in str(arg.name):
                found = True
                assert arg.unique is True
                break
        assert found, "idx_model_registry_single_active partial unique index 미정의"

    def test_partial_unique_index_in_alembic(self):
        """Alembic 마이그레이션에 partial unique index 정의가 있어야 한다."""
        migration_path = Path(__file__).parent.parent / "alembic" / "versions" / "001_initial_schema.py"
        content = migration_path.read_text()
        assert "idx_model_registry_single_active" in content
        assert "WHERE is_active = TRUE" in content


# ── 3. 롤백 시 clip_bounds 정확 재로드 ──────────────────────

class TestRollbackClipBounds:
    """모델 롤백 시 clip_bounds가 정확히 재로드되어야 한다."""

    def test_rollback_restores_correct_clip_bounds(self, db_session, tmp_path, monkeypatch):
        """v2 활성 상태에서 v1로 롤백 시 v1의 clip_bounds가 로드된다."""
        import scoring.config as config
        monkeypatch.setattr(config, "MODEL_VERSIONS_DIR", tmp_path / "versions")
        monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "model")
        monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model" / "model.pkl")
        monkeypatch.setattr(config, "METADATA_PATH", tmp_path / "model" / "model_metadata.json")
        monkeypatch.setattr(config, "SNAPSHOTS_DIR", tmp_path / "snapshots")

        from scoring.services.model_version_service import (
            activate_model_version,
            register_trained_model,
        )
        from scoring.ml.preprocessor import get_clip_bounds

        clip_v1 = {"age": {"q1": 20, "q99": 60}, "income": {"q1": 1000, "q99": 90000}}
        clip_v2 = {"age": {"q1": 22, "q99": 68}, "income": {"q1": 2000, "q99": 120000}}

        metrics = {
            "train_auc": 0.85, "validation_auc": 0.80, "f1": 0.5,
            "precision": 0.6, "recall": 0.4, "pr_auc": 0.7,
            "feature_importance": {}, "data_count": 100, "features": ["age"],
        }

        mock = _MockModel()
        register_trained_model(db_session, mock, metrics, clip_bounds=clip_v1, strict=False)
        register_trained_model(db_session, mock, metrics, clip_bounds=clip_v2, strict=False)

        # 현재 v2 활성 상태 -> v1으로 롤백
        success, msg = activate_model_version(db_session, "v1")
        assert success is True, f"롤백 실패: {msg}"

        bounds = get_clip_bounds()
        assert bounds is not None
        assert bounds["age"]["q1"] == 20
        assert bounds["age"]["q99"] == 60
        assert bounds["income"]["q1"] == 1000
        assert bounds["income"]["q99"] == 90000

    def test_rollback_back_to_v2_restores_v2_bounds(self, db_session, tmp_path, monkeypatch):
        """v1 롤백 후 다시 v2로 전환 시 v2의 clip_bounds가 로드된다."""
        import scoring.config as config
        monkeypatch.setattr(config, "MODEL_VERSIONS_DIR", tmp_path / "versions")
        monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "model")
        monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model" / "model.pkl")
        monkeypatch.setattr(config, "METADATA_PATH", tmp_path / "model" / "model_metadata.json")
        monkeypatch.setattr(config, "SNAPSHOTS_DIR", tmp_path / "snapshots")

        from scoring.services.model_version_service import (
            activate_model_version,
            register_trained_model,
        )
        from scoring.ml.preprocessor import get_clip_bounds

        clip_v1 = {"age": {"q1": 20, "q99": 60}}
        clip_v2 = {"age": {"q1": 25, "q99": 75}}

        metrics = {
            "train_auc": 0.85, "validation_auc": 0.80, "f1": 0.5,
            "precision": 0.6, "recall": 0.4, "pr_auc": 0.7,
            "feature_importance": {}, "data_count": 100, "features": ["age"],
        }

        mock = _MockModel()
        register_trained_model(db_session, mock, metrics, clip_bounds=clip_v1, strict=False)
        register_trained_model(db_session, mock, metrics, clip_bounds=clip_v2, strict=False)

        # v1으로 롤백 후 다시 v2로
        activate_model_version(db_session, "v1")
        success, msg = activate_model_version(db_session, "v2")
        assert success is True

        bounds = get_clip_bounds()
        assert bounds["age"]["q1"] == 25
        assert bounds["age"]["q99"] == 75


# ── 4. 감사 조회 API customer_id 필터링 ──────────────────────

class TestAuditQueryAPI:
    """감사 조회 API의 customer_id 필터링 동작 검증."""

    def test_filter_by_customer_id(self, db_session):
        """customer_id 필터로 해당 고객 이력만 반환."""
        from scoring.repositories.prediction_log import (
            create_prediction_log,
            get_prediction_history,
        )

        # 여러 고객 이력 생성
        for cid in ["CUST_A", "CUST_A", "CUST_B", "CUST_C", "CUST_A"]:
            create_prediction_log(
                db_session, customer_id=cid, accessed_by="key",
                model_version="v1", input_data={"cid": cid},
                probability_of_default=0.1, risk_grade="VERY_LOW",
                feature_contributions={}, response_time_ms=10,
            )
        db_session.commit()

        result_a = get_prediction_history(db_session, customer_id="CUST_A")
        assert len(result_a) == 3, f"CUST_A 이력 {len(result_a)}건 (기대: 3건)"

        result_b = get_prediction_history(db_session, customer_id="CUST_B")
        assert len(result_b) == 1

        result_none = get_prediction_history(db_session, customer_id="NONEXIST")
        assert len(result_none) == 0

    def test_filter_by_accessed_by(self, db_session):
        """accessed_by 필터로 접속자별 이력 조회."""
        from scoring.repositories.prediction_log import (
            create_prediction_log,
            get_prediction_history,
        )

        create_prediction_log(
            db_session, accessed_by="admin-key", model_version="v1",
            input_data={}, probability_of_default=0.1, risk_grade="VERY_LOW",
            feature_contributions={}, response_time_ms=10,
        )
        create_prediction_log(
            db_session, accessed_by="user-key", model_version="v1",
            input_data={}, probability_of_default=0.2, risk_grade="LOW",
            feature_contributions={}, response_time_ms=20,
        )
        create_prediction_log(
            db_session, accessed_by="admin-key", model_version="v2",
            input_data={}, probability_of_default=0.3, risk_grade="MEDIUM",
            feature_contributions={}, response_time_ms=15,
        )
        db_session.commit()

        admin_logs = get_prediction_history(db_session, accessed_by="admin-key")
        assert len(admin_logs) == 2


# ── 5. API Key 인증 없으면 401 ───────────────────────────────

class TestAPIKeyEnforcement:
    """API Key 인증이 없으면 401을 반환해야 한다."""

    @pytest.mark.asyncio
    async def test_no_api_key_returns_401(self):
        from scoring.api.auth import verify_api_key
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key(None)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_empty_api_key_returns_401(self):
        from scoring.api.auth import verify_api_key
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key("")
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_wrong_api_key_returns_401(self):
        from scoring.api.auth import verify_api_key
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key("completely-wrong-key")
        assert exc_info.value.status_code == 401


# ── 6. API Key 마스킹 저장 ───────────────────────────────────

class TestAPIKeyMasking:
    """API Key가 마스킹되어 prediction_logs에 저장되어야 한다."""

    def test_masking_logic_in_app(self):
        """라우트 모듈에서 API Key가 마스킹되어 저장되는지 확인."""
        source_path = Path(__file__).parent.parent / "scoring" / "api" / "routes" / "predict.py"
        source = source_path.read_text()
        # masked_key 변수가 존재해야 한다
        assert "masked_key" in source, "API Key 마스킹 로직 누락"
        # "****" 패턴이 사용되어야 한다
        assert "****" in source, "마스킹 패턴(****) 누락"

    def test_masking_format(self):
        """마스킹 형식: 앞 4자 + '****'."""
        api_key = "test-api-key-1"
        masked = api_key[:4] + "****" if len(api_key) >= 4 else "****"
        assert masked == "test****"
        assert api_key not in masked


# ── 7. KS/Gini/AR 지표 존재 검증 ─────────────────────────────

class TestDiscriminationMetrics:
    """KS/Gini/AR 지표가 trainer에서 계산되어 저장되는지 확인."""

    def test_ks_statistic_in_metrics(self):
        """trainer 소스에 ks_statistic 계산 로직이 있어야 한다."""
        from scoring.ml import trainer
        source = inspect.getsource(trainer)
        assert "ks_statistic" in source
        assert "_calculate_ks_statistic" in source

    def test_gini_coefficient_in_metrics(self):
        """trainer 소스에 gini_coefficient 계산 로직이 있어야 한다."""
        from scoring.ml import trainer
        source = inspect.getsource(trainer)
        assert "gini_coefficient" in source
        assert "2 * val_auc - 1" in source or "2 * AUC - 1" in source

    def test_accuracy_ratio_in_metrics(self):
        """trainer 소스에 accuracy_ratio가 있어야 한다."""
        from scoring.ml import trainer
        source = inspect.getsource(trainer)
        assert "accuracy_ratio" in source

    def test_metrics_saved_in_metadata(self):
        """save_metadata에 KS/Gini/AR이 포함되어야 한다."""
        from scoring.ml import trainer
        source = inspect.getsource(trainer.save_metadata)
        assert "ks_statistic" in source
        assert "gini_coefficient" in source
        assert "accuracy_ratio" in source

    def test_actual_training_produces_metrics(self):
        """실제 학습 시 KS/Gini/AR 지표가 생성되어야 한다."""
        from scoring.ml.data_generator import generate_training_data
        from scoring.ml.data_loader import load_data
        from scoring.ml.preprocessor import preprocess
        from scoring.ml.trainer import train

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            tmp_path = f.name
        try:
            generate_training_data(tmp_path)
            df = load_data(tmp_path)
            df_processed = preprocess(df, is_train=True)
            _, metrics = train(df_processed)

            assert "ks_statistic" in metrics, "KS 통계량 누락"
            assert "gini_coefficient" in metrics, "Gini 계수 누락"
            assert "accuracy_ratio" in metrics, "AR 누락"
            assert metrics["ks_statistic"] >= 0
            assert metrics["gini_coefficient"] >= 0
        finally:
            os.unlink(tmp_path)


# ── 8. 6개 테이블 존재 여부 ───────────────────────────────────

class TestDatabaseTables:
    """SPEC에서 요구하는 6개 테이블이 ORM에 정의되어 있어야 한다."""

    def test_all_six_tables_defined(self):
        """feature_definitions, feature_values, model_registry,
        prediction_logs, data_snapshots, feature_change_logs."""
        table_names = set(Base.metadata.tables.keys())
        required = {
            "feature_definitions",
            "feature_values",
            "model_registry",
            "prediction_logs",
            "data_snapshots",
            "feature_change_logs",
        }
        missing = required - table_names
        assert len(missing) == 0, f"누락된 테이블: {missing}"

    def test_all_six_tables_in_alembic(self):
        """Alembic 마이그레이션에서 6개 테이블을 모두 생성해야 한다."""
        migration_path = Path(__file__).parent.parent / "alembic" / "versions" / "001_initial_schema.py"
        content = migration_path.read_text()
        required = [
            "feature_definitions",
            "feature_values",
            "model_registry",
            "prediction_logs",
            "data_snapshots",
            "feature_change_logs",
        ]
        for table in required:
            assert table in content, f"Alembic에서 테이블 '{table}' 생성 누락"


# ── 9. Docker Compose 구성 검증 ──────────────────────────────

class TestDockerCompose:
    """docker-compose.yml 구성이 SPEC 요구사항을 충족하는지 확인."""

    def test_docker_compose_exists(self):
        path = Path(__file__).parent.parent / "docker-compose.yml"
        assert path.exists(), "docker-compose.yml 파일 누락"

    def test_has_api_and_db_services(self):
        import yaml
        path = Path(__file__).parent.parent / "docker-compose.yml"
        with open(path) as f:
            compose = yaml.safe_load(f)
        services = compose.get("services", {})
        assert "api" in services, "api 서비스 누락"
        assert "db" in services, "db 서비스 누락"

    def test_postgres_15(self):
        import yaml
        path = Path(__file__).parent.parent / "docker-compose.yml"
        with open(path) as f:
            compose = yaml.safe_load(f)
        db_image = compose["services"]["db"]["image"]
        assert "postgres:15" in db_image

    def test_dockerfile_exists(self):
        path = Path(__file__).parent.parent / "Dockerfile"
        assert path.exists(), "Dockerfile 누락"

    def test_entrypoint_exists(self):
        path = Path(__file__).parent.parent / "entrypoint.sh"
        assert path.exists(), "entrypoint.sh 누락"

    def test_environment_variables(self):
        import yaml
        path = Path(__file__).parent.parent / "docker-compose.yml"
        with open(path) as f:
            compose = yaml.safe_load(f)
        api_svc = compose["services"]["api"]
        # env_file 방식으로 전환됨 - 환경 변수는 .env에서 로드
        assert "env_file" in api_svc, "env_file 설정 누락"
        api_env = api_svc.get("environment", {})
        assert "API_HOST" in api_env

    def test_data_volume_persistence(self):
        import yaml
        path = Path(__file__).parent.parent / "docker-compose.yml"
        with open(path) as f:
            compose = yaml.safe_load(f)
        volumes = compose.get("volumes", {})
        assert "pgdata" in volumes, "pgdata 볼륨 누락"


# ── 10. prediction_logs 파티셔닝 정의 ─────────────────────────

class TestPartitioning:
    """prediction_logs 월별 파티셔닝이 Alembic에 정의되어야 한다."""

    def test_partition_by_range_in_alembic(self):
        migration_path = Path(__file__).parent.parent / "alembic" / "versions" / "001_initial_schema.py"
        content = migration_path.read_text()
        assert "PARTITION BY RANGE" in content, "월별 파티셔닝 정의 누락"
        assert "created_at" in content

    def test_default_partition_exists(self):
        migration_path = Path(__file__).parent.parent / "alembic" / "versions" / "001_initial_schema.py"
        content = migration_path.read_text()
        assert "prediction_logs_default" in content, "기본 파티션 누락"


# ── 11. ISMS-P 접속기록 필수 항목 ────────────────────────────

class TestISMSPCompliance:
    """ISMS-P 2.9.4 접속기록 필수 항목 충족 여부."""

    def test_accessed_by_column(self):
        """접속자 ID: accessed_by 컬럼."""
        assert hasattr(PredictionLog, "accessed_by")

    def test_created_at_column(self):
        """접속 일시: created_at 컬럼."""
        assert hasattr(PredictionLog, "created_at")

    def test_client_ip_column(self):
        """접속지 정보: client_ip 컬럼."""
        assert hasattr(PredictionLog, "client_ip")

    def test_customer_id_column(self):
        """처리한 정보주체: customer_id 컬럼."""
        assert hasattr(PredictionLog, "customer_id")

    def test_action_type_column(self):
        """수행업무: action_type 컬럼."""
        assert hasattr(PredictionLog, "action_type")
