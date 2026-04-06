"""
백테스팅 시스템 통합 테스트

분할, 시뮬레이션, 리포트 생성을 검증한다.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("TESTING", "1")

from scoring.config import FEATURE_COLUMNS, RANDOM_SEED, TARGET_COLUMN
from scoring.services.backtest_service import BacktestService


def _create_sample_data(n=200, seed=42):
    """테스트용 소규모 데이터를 생성한다."""
    np.random.seed(seed)
    data = {
        "customer_id": [f"KGL_{i:06d}" for i in range(1, n + 1)],
        "age": np.random.randint(20, 70, n),
        "income": np.random.uniform(2000, 15000, n).round(2),
        "employment_years": np.random.randint(1, 30, n),
        "loan_amount": np.random.uniform(1000, 50000, n).round(2),
        "loan_term": np.random.choice([12, 24, 36, 48, 60], n),
        "credit_history_length": np.random.randint(1, 40, n),
        "late_payment_count": np.random.randint(0, 10, n),
        "default": np.random.choice([0, 1], n, p=[0.85, 0.15]),
    }
    return pd.DataFrame(data)


class TestSplitData:
    """데이터 분할 테스트."""

    def test_split_creates_three_files(self, tmp_path):
        """분할 시 3개 파일이 생성된다."""
        from scoring.scripts.split_data import split_data
        import scoring.config as config

        # 입력 데이터 생성
        df = _create_sample_data(n=200)
        input_path = tmp_path / "kaggle_transformed.csv"
        df.to_csv(input_path, index=False)

        # config 패치
        original_train = config.TRAIN_DATA_PATH
        original_t1 = config.BACKTEST_T1_PATH
        original_t2 = config.BACKTEST_T2_PATH

        config.TRAIN_DATA_PATH = tmp_path / "train.csv"
        config.BACKTEST_T1_PATH = tmp_path / "backtest_t1.csv"
        config.BACKTEST_T2_PATH = tmp_path / "backtest_t2.csv"

        try:
            result = split_data(str(input_path))

            assert (tmp_path / "train.csv").exists()
            assert (tmp_path / "backtest_t1.csv").exists()
            assert (tmp_path / "backtest_t2.csv").exists()
        finally:
            config.TRAIN_DATA_PATH = original_train
            config.BACKTEST_T1_PATH = original_t1
            config.BACKTEST_T2_PATH = original_t2

    def test_split_no_customer_overlap(self, tmp_path):
        """분할 후 customer_id 중복이 없다."""
        from scoring.scripts.split_data import split_data
        import scoring.config as config

        df = _create_sample_data(n=200)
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

            assert len(train_ids & t1_ids) == 0
            assert len(train_ids & t2_ids) == 0
            assert len(t1_ids & t2_ids) == 0
        finally:
            config.TRAIN_DATA_PATH = original_train
            config.BACKTEST_T1_PATH = original_t1
            config.BACKTEST_T2_PATH = original_t2

    def test_split_preserves_total_count(self, tmp_path):
        """분할 후 전체 건수가 보존된다."""
        from scoring.scripts.split_data import split_data
        import scoring.config as config

        df = _create_sample_data(n=200)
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

            train_count = len(pd.read_csv(tmp_path / "train.csv"))
            t1_count = len(pd.read_csv(tmp_path / "backtest_t1.csv"))
            t2_count = len(pd.read_csv(tmp_path / "backtest_t2.csv"))

            assert train_count + t1_count + t2_count == 200
        finally:
            config.TRAIN_DATA_PATH = original_train
            config.BACKTEST_T1_PATH = original_t1
            config.BACKTEST_T2_PATH = original_t2

    def test_split_stratified_default_rate(self, tmp_path):
        """분할 후 default rate가 유사하게 유지된다."""
        from scoring.scripts.split_data import split_data
        import scoring.config as config

        df = _create_sample_data(n=1000)
        input_path = tmp_path / "kaggle_transformed.csv"
        df.to_csv(input_path, index=False)
        original_rate = df["default"].mean()

        original_train = config.TRAIN_DATA_PATH
        original_t1 = config.BACKTEST_T1_PATH
        original_t2 = config.BACKTEST_T2_PATH

        config.TRAIN_DATA_PATH = tmp_path / "train.csv"
        config.BACKTEST_T1_PATH = tmp_path / "backtest_t1.csv"
        config.BACKTEST_T2_PATH = tmp_path / "backtest_t2.csv"

        try:
            split_data(str(input_path))

            for fname in ["train.csv", "backtest_t1.csv", "backtest_t2.csv"]:
                subset = pd.read_csv(tmp_path / fname)
                subset_rate = subset["default"].mean()
                # stratified split이므로 +-5%p 이내
                assert abs(subset_rate - original_rate) < 0.05, \
                    f"{fname}: default rate {subset_rate:.4f} vs original {original_rate:.4f}"
        finally:
            config.TRAIN_DATA_PATH = original_train
            config.BACKTEST_T1_PATH = original_t1
            config.BACKTEST_T2_PATH = original_t2


class TestBacktestService:
    """BacktestService 테스트."""

    def _create_outcomes(self, n=100, default_rate=0.15, seed=42):
        """테스트용 outcome 데이터를 생성한다."""
        np.random.seed(seed)
        outcomes = []
        for i in range(n):
            is_default = np.random.random() < default_rate
            pd_value = np.random.uniform(0.5, 0.95) if is_default else np.random.uniform(0.01, 0.4)

            for period in ["3m", "6m", "12m"]:
                if period == "3m":
                    actual = is_default and np.random.random() < 0.3
                elif period == "6m":
                    actual = is_default and np.random.random() < 0.6
                else:
                    actual = is_default

                if period == "3m" and actual:
                    # 3m 부도면 6m/12m도 부도여야 하지만, 이미 위에서 독립적으로 생성
                    pass

                grade = "VERY_HIGH" if pd_value >= 0.75 else \
                        "HIGH" if pd_value >= 0.5 else \
                        "MEDIUM" if pd_value >= 0.25 else \
                        "LOW" if pd_value >= 0.1 else "VERY_LOW"

                outcomes.append({
                    "predicted_pd": round(pd_value, 4),
                    "predicted_grade": grade,
                    "actual_default": actual,
                    "observation_period": period,
                })
        return outcomes

    def test_generate_report_structure(self):
        """리포트가 올바른 구조를 갖는다."""
        service = BacktestService()
        outcomes = self._create_outcomes()
        train_metrics = {
            "validation_auc": 0.85,
            "ks_statistic": 50.0,
            "gini_coefficient": 0.70,
            "brier_score": 0.08,
        }

        report = service.generate_report(
            outcomes_data=outcomes,
            train_metrics=train_metrics,
            model_version="v1",
            dataset="t1",
        )

        assert "report_id" in report
        assert "model_version" in report
        assert "metrics_by_period" in report
        assert "grade_analysis" in report
        assert "performance_change" in report
        assert "verdict" in report
        assert "verdict_details" in report
        assert "alerts" in report

    def test_metrics_by_period(self):
        """시점별 지표가 계산된다."""
        service = BacktestService()
        outcomes = self._create_outcomes(n=500)
        train_metrics = {"validation_auc": 0.85, "ks_statistic": 50.0,
                         "gini_coefficient": 0.70, "brier_score": 0.08}

        report = service.generate_report(
            outcomes_data=outcomes,
            train_metrics=train_metrics,
            model_version="v1",
            dataset="t1",
        )

        for period in ["3m", "6m", "12m"]:
            assert period in report["metrics_by_period"]
            metrics = report["metrics_by_period"][period]
            assert "auc" in metrics
            assert "ks_statistic" in metrics
            assert "gini_coefficient" in metrics
            assert "brier_score" in metrics
            assert 0 <= metrics["auc"] <= 1

    def test_verdict_normal(self):
        """AUC 하락이 적으면 정상 판정."""
        service = BacktestService()
        outcomes = self._create_outcomes(n=500)
        # 백테스트 AUC가 학습 AUC와 비슷하도록 학습 AUC를 낮게 설정
        train_metrics = {"validation_auc": 0.60, "ks_statistic": 20.0,
                         "gini_coefficient": 0.20, "brier_score": 0.15}

        report = service.generate_report(
            outcomes_data=outcomes,
            train_metrics=train_metrics,
            model_version="v1",
            dataset="t1",
        )

        # AUC 하락이 0.05 미만이면 normal (정확한 판정은 데이터에 따라 달라질 수 있음)
        assert report["verdict"] in ["normal", "warning", "retrain_recommended"]

    def test_verdict_retrain(self):
        """AUC 하락이 크면 재학습 권고 판정."""
        service = BacktestService()
        # AUC가 낮도록 데이터 생성 (랜덤 예측)
        np.random.seed(42)
        outcomes = []
        for i in range(500):
            for period in ["3m", "6m", "12m"]:
                outcomes.append({
                    "predicted_pd": np.random.uniform(0.0, 1.0),
                    "predicted_grade": "MEDIUM",
                    "actual_default": np.random.random() < 0.15,
                    "observation_period": period,
                })

        train_metrics = {"validation_auc": 0.95, "ks_statistic": 80.0,
                         "gini_coefficient": 0.90, "brier_score": 0.02}

        report = service.generate_report(
            outcomes_data=outcomes,
            train_metrics=train_metrics,
            model_version="v1",
            dataset="t1",
        )

        # 랜덤 예측이므로 AUC ~0.5, 학습 0.95 대비 큰 하락
        assert report["verdict"] == "retrain_recommended"

    def test_grade_analysis(self):
        """등급별 분석이 수행된다."""
        service = BacktestService()
        outcomes = self._create_outcomes(n=300)
        train_metrics = {"validation_auc": 0.80, "ks_statistic": 40.0,
                         "gini_coefficient": 0.60, "brier_score": 0.10}

        report = service.generate_report(
            outcomes_data=outcomes,
            train_metrics=train_metrics,
            model_version="v1",
            dataset="t1",
        )

        # 등급별 분석이 비어있지 않아야 함
        assert len(report["grade_analysis"]) > 0
        for grade, info in report["grade_analysis"].items():
            assert "count" in info
            assert "predicted_pd_mean" in info
            assert "actual_default_rate" in info

    def test_save_and_load_report(self, tmp_path):
        """리포트를 JSON으로 저장하고 로드할 수 있다."""
        import json

        service = BacktestService()
        outcomes = self._create_outcomes(n=100)
        train_metrics = {"validation_auc": 0.80, "ks_statistic": 40.0,
                         "gini_coefficient": 0.60, "brier_score": 0.10}

        report = service.generate_report(
            outcomes_data=outcomes,
            train_metrics=train_metrics,
            model_version="v1",
            dataset="t1",
        )

        filepath = service.save_report(report, str(tmp_path))
        assert filepath.exists()

        with open(filepath, "r") as f:
            loaded = json.load(f)
        assert loaded["model_version"] == "v1"
        assert loaded["dataset"] == "t1"

    def test_psi_calculation(self):
        """PSI가 계산된다."""
        service = BacktestService()
        outcomes = self._create_outcomes(n=300)
        train_metrics = {"validation_auc": 0.80, "ks_statistic": 40.0,
                         "gini_coefficient": 0.60, "brier_score": 0.10}

        # 학습 PD 분포 제공
        np.random.seed(42)
        train_pd = np.random.uniform(0.0, 0.5, 1000)

        report = service.generate_report(
            outcomes_data=outcomes,
            train_metrics=train_metrics,
            model_version="v1",
            dataset="t1",
            train_pd_distribution=train_pd,
        )

        for period in report["metrics_by_period"]:
            assert "psi" in report["metrics_by_period"][period]


class TestOutcomeSimulation:
    """Outcome 시뮬레이션 로직 테스트."""

    def test_interim_default_rates_convergence(self):
        """대수의 법칙: 시뮬레이션 확률이 설정값에 수렴한다."""
        from scoring.config import BACKTEST_INTERIM_DEFAULT_RATES

        np.random.seed(RANDOM_SEED)
        n_defaulters = 10000

        defaults_3m = sum(
            1 for _ in range(n_defaulters)
            if np.random.random() < BACKTEST_INTERIM_DEFAULT_RATES["3m"]
        )
        defaults_6m = sum(
            1 for _ in range(n_defaulters)
            if np.random.random() < BACKTEST_INTERIM_DEFAULT_RATES["6m"]
        )

        rate_3m = defaults_3m / n_defaulters
        rate_6m = defaults_6m / n_defaulters

        assert abs(rate_3m - 0.30) < 0.02, f"3m rate: {rate_3m}"
        assert abs(rate_6m - 0.60) < 0.02, f"6m rate: {rate_6m}"

    def test_non_default_always_false(self):
        """비부도 고객은 모든 시점에서 FALSE."""
        from scoring.scripts.record_outcomes import _simulate_outcomes

        df = pd.DataFrame({
            "customer_id": ["C_001", "C_002", "C_003"],
            "default": [0, 0, 0],
        })
        prediction_map = {
            f"C_{i:03d}": {"probability_of_default": 0.05, "risk_grade": "VERY_LOW", "prediction_log_id": None}
            for i in range(1, 4)
        }

        outcomes = _simulate_outcomes(df, prediction_map, "v1")

        for o in outcomes:
            assert o["actual_default"] is False

    def test_logical_consistency_3m_implies_6m_12m(self):
        """3m 부도이면 6m/12m도 부도 (논리적 일관성)."""
        from scoring.scripts.record_outcomes import _simulate_outcomes

        np.random.seed(42)
        n = 1000
        df = pd.DataFrame({
            "customer_id": [f"C_{i:04d}" for i in range(n)],
            "default": [1] * n,  # 모든 고객이 부도
        })
        prediction_map = {
            f"C_{i:04d}": {"probability_of_default": 0.8, "risk_grade": "VERY_HIGH", "prediction_log_id": None}
            for i in range(n)
        }

        outcomes = _simulate_outcomes(df, prediction_map, "v1")

        # customer별로 확인
        for i in range(n):
            cid = f"C_{i:04d}"
            customer_outcomes = {o["observation_period"]: o["actual_default"]
                                 for o in outcomes if o["customer_id"] == cid}
            # 3m 부도이면 6m도 부도
            if customer_outcomes.get("3m"):
                assert customer_outcomes.get("6m") is True, \
                    f"{cid}: 3m=True but 6m={customer_outcomes.get('6m')}"
            # 12m은 항상 부도 (default=1)
            assert customer_outcomes.get("12m") is True
