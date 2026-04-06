"""
Look-ahead bias 방지 자동 검증 테스트

L-1 ~ L-9 체크리스트를 자동으로 검증한다.
"""

import ast
import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("TESTING", "1")

# 프로젝트 루트
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCORING_DIR = PROJECT_ROOT / "scoring"


class TestPhysicalSeparation:
    """L-1 ~ L-3: 물리적 분리 검증."""

    def test_l1_separate_file_paths(self):
        """L-1: T0/T1/T2 파일 경로가 물리적으로 분리되어 있다."""
        from scoring.config import TRAIN_DATA_PATH, BACKTEST_T1_PATH, BACKTEST_T2_PATH

        assert TRAIN_DATA_PATH.name == "train.csv"
        assert BACKTEST_T1_PATH.name == "backtest_t1.csv"
        assert BACKTEST_T2_PATH.name == "backtest_t2.csv"

        # 3개 경로가 모두 다른지 확인
        paths = {str(TRAIN_DATA_PATH), str(BACKTEST_T1_PATH), str(BACKTEST_T2_PATH)}
        assert len(paths) == 3

    def test_l3_train_script_only_uses_train_csv(self):
        """L-3: train.py가 T1/T2 경로를 참조하지 않는다."""
        train_script = SCORING_DIR / "scripts" / "train.py"
        content = train_script.read_text()

        assert "backtest_t1" not in content.lower(), \
            "train.py가 backtest_t1을 참조합니다"
        assert "backtest_t2" not in content.lower(), \
            "train.py가 backtest_t2를 참조합니다"


class TestNoDefaultAccess:
    """L-4 ~ L-6: 예측 시 default 접근 차단 검증."""

    def test_l4_simulate_predictions_reads_only_features(self):
        """L-4: simulate_predictions.py가 FEATURE_COLUMNS + customer_id만 읽는다."""
        script_path = SCORING_DIR / "scripts" / "simulate_predictions.py"
        content = script_path.read_text()

        # usecols 사용 확인
        assert "usecols" in content, \
            "simulate_predictions.py가 usecols를 사용하지 않습니다"

        # COLS_TO_READ 정의 확인
        assert "COLS_TO_READ" in content or "FEATURE_COLUMNS" in content

    def test_l5_simulate_predictions_asserts_no_default(self):
        """L-5: simulate_predictions.py가 default 컬럼 부재를 assert한다."""
        script_path = SCORING_DIR / "scripts" / "simulate_predictions.py"
        content = script_path.read_text()

        # assert 'default' not in df.columns 패턴 확인
        assert re.search(r"assert\s+['\"]default['\"]\s+not\s+in\s+df\.columns", content), \
            "simulate_predictions.py에 default 컬럼 부재 assert가 없습니다"

    def test_l6_predictor_uses_only_feature_columns(self):
        """L-6: predict() 함수가 FEATURE_COLUMNS만 사용한다."""
        predictor_path = SCORING_DIR / "ml" / "predictor.py"
        content = predictor_path.read_text()

        # FEATURE_COLUMNS + DERIVED_FEATURES만 사용 확인
        assert "FEATURE_COLUMNS" in content
        assert "DERIVED_FEATURES" in content

        # default를 피처로 사용하지 않는지 확인
        # predict 함수 내에서 TARGET_COLUMN이나 "default"를 피처로 접근하지 않아야 함
        assert "TARGET_COLUMN" not in content, \
            "predictor.py가 TARGET_COLUMN을 임포트합니다 (예측 시 불필요)"


class TestCodeSeparation:
    """L-7 ~ L-9: 예측/outcome 코드 분리 검증."""

    def test_l7_separate_scripts(self):
        """L-7: simulate_predictions.py와 record_outcomes.py가 별도 파일이다."""
        sim_path = SCORING_DIR / "scripts" / "simulate_predictions.py"
        rec_path = SCORING_DIR / "scripts" / "record_outcomes.py"

        assert sim_path.exists(), "simulate_predictions.py가 존재하지 않습니다"
        assert rec_path.exists(), "record_outcomes.py가 존재하지 않습니다"
        assert sim_path != rec_path

    def test_l8_simulate_predictions_no_default_column_access(self):
        """L-8: simulate_predictions.py에서 default 컬럼 데이터를 직접 참조하지 않는다."""
        script_path = SCORING_DIR / "scripts" / "simulate_predictions.py"
        content = script_path.read_text()

        # 소스 코드를 AST로 파싱하여 'default' 문자열 사용을 검사
        # 허용: assert문에서의 'default' 사용, 변수명/함수명에서의 default (actual_default 등은 이 파일에 없어야 함)
        lines = content.split("\n")
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            # 주석은 건너뜀
            if stripped.startswith("#"):
                continue
            # assert문은 허용 (look-ahead bias 방지 검증)
            if stripped.startswith("assert"):
                continue
            # import문은 건너뜀
            if stripped.startswith("from") or stripped.startswith("import"):
                continue
            # 문자열 리터럴에서 'default' 컬럼 접근 검사
            # df["default"], df['default'], row["default"], row['default']
            if re.search(r'''[\['"](default)['"]\]''', stripped):
                pytest.fail(
                    f"simulate_predictions.py 라인 {i}에서 default 컬럼 접근: {stripped}"
                )

    def test_l9_record_outcomes_no_predict_call(self):
        """L-9: record_outcomes.py에 predict() 함수 호출이 없다."""
        script_path = SCORING_DIR / "scripts" / "record_outcomes.py"
        content = script_path.read_text()

        # predict() 함수 직접 호출 검사
        # 허용: "prediction" 관련 변수명, "predicted" 등
        # 금지: predict(model, ...) 형태의 호출
        assert "from scoring.ml.predictor import" not in content or \
               "predict," not in content.split("from scoring.ml.predictor import")[-1].split("\n")[0] if "from scoring.ml.predictor import" in content else True, \
            "record_outcomes.py가 predictor.predict를 임포트합니다"

        # predict( 패턴 검사 (함수 호출)
        lines = content.split("\n")
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if stripped.startswith("from") or stripped.startswith("import"):
                continue
            # predict() 함수 호출 (predict_service, prediction_log 등은 허용)
            if re.search(r'\bpredict\s*\(', stripped):
                # load_metadata는 허용
                if "load_metadata" in stripped:
                    continue
                pytest.fail(
                    f"record_outcomes.py 라인 {i}에서 predict() 호출: {stripped}"
                )


class TestSplitDataIntegrity:
    """분할 후 데이터 무결성 검증."""

    def test_split_no_overlap(self, tmp_path):
        """분할된 3개 파일 간 customer_id 중복이 없다."""
        import numpy as np
        import pandas as pd
        from scoring.scripts.split_data import split_data
        import scoring.config as config

        np.random.seed(42)
        n = 200
        df = pd.DataFrame({
            "customer_id": [f"KGL_{i:06d}" for i in range(1, n + 1)],
            "age": np.random.randint(20, 70, n),
            "income": np.random.uniform(2000, 15000, n).round(2),
            "employment_years": np.random.randint(1, 30, n),
            "loan_amount": np.random.uniform(1000, 50000, n).round(2),
            "loan_term": np.random.choice([12, 24, 36, 48, 60], n),
            "credit_history_length": np.random.randint(1, 40, n),
            "late_payment_count": np.random.randint(0, 10, n),
            "default": np.random.choice([0, 1], n, p=[0.85, 0.15]),
        })

        input_path = tmp_path / "kaggle_transformed.csv"
        df.to_csv(input_path, index=False)

        original_train = config.TRAIN_DATA_PATH
        original_t1 = config.BACKTEST_T1_PATH
        original_t2 = config.BACKTEST_T2_PATH

        config.TRAIN_DATA_PATH = tmp_path / "train.csv"
        config.BACKTEST_T1_PATH = tmp_path / "backtest_t1.csv"
        config.BACKTEST_T2_PATH = tmp_path / "backtest_t2.csv"

        try:
            split_data(str(input_path))

            train_ids = set(pd.read_csv(tmp_path / "train.csv")["customer_id"])
            t1_ids = set(pd.read_csv(tmp_path / "backtest_t1.csv")["customer_id"])
            t2_ids = set(pd.read_csv(tmp_path / "backtest_t2.csv")["customer_id"])

            assert len(train_ids & t1_ids) == 0, "T0과 T1 간 customer_id 중복"
            assert len(train_ids & t2_ids) == 0, "T0과 T2 간 customer_id 중복"
            assert len(t1_ids & t2_ids) == 0, "T1과 T2 간 customer_id 중복"
            assert len(train_ids) + len(t1_ids) + len(t2_ids) == n
        finally:
            config.TRAIN_DATA_PATH = original_train
            config.BACKTEST_T1_PATH = original_t1
            config.BACKTEST_T2_PATH = original_t2


class TestPredictionUsesOnlyFeatures:
    """예측 시 FEATURE_COLUMNS만 사용하는지 검증."""

    def test_feature_columns_are_7(self):
        """FEATURE_COLUMNS가 정확히 7개이다."""
        from scoring.config import FEATURE_COLUMNS
        assert len(FEATURE_COLUMNS) == 7

    def test_default_not_in_feature_columns(self):
        """default가 FEATURE_COLUMNS에 포함되지 않는다."""
        from scoring.config import FEATURE_COLUMNS
        assert "default" not in FEATURE_COLUMNS

    def test_default_not_in_derived_features(self):
        """default가 DERIVED_FEATURES에 포함되지 않는다."""
        from scoring.config import DERIVED_FEATURES
        assert "default" not in DERIVED_FEATURES
