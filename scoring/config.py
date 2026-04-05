"""
전역 설정 모듈

프로젝트 전반에서 사용되는 설정값을 중앙 집중 관리한다.
하드코딩된 매직 넘버를 방지하고 재현성을 보장한다.
"""

import os
from pathlib import Path

# ── 프로젝트 경로 ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model"
TRAIN_DATA_PATH = DATA_DIR / "train.csv"
MODEL_PATH = MODEL_DIR / "model.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

# ── 재현성 ────────────────────────────────────────────────
RANDOM_SEED = 42

# ── 합성 데이터 생성 ──────────────────────────────────────
DATA_GENERATION = {
    "n_samples": 1000,
    "default_rate_range": (0.10, 0.15),
    "outlier_ratio": 0.03,
}

# ── 데이터 스키마 ─────────────────────────────────────────
REQUIRED_COLUMNS = [
    "customer_id",
    "age",
    "income",
    "employment_years",
    "loan_amount",
    "loan_term",
    "credit_history_length",
    "late_payment_count",
    "default",
]

FEATURE_COLUMNS = [
    "age",
    "income",
    "employment_years",
    "loan_amount",
    "loan_term",
    "credit_history_length",
    "late_payment_count",
]

TARGET_COLUMN = "default"

# ── 파생 피처 목록 ────────────────────────────────────────
DERIVED_FEATURES = [
    "debt_to_income_ratio",
    "monthly_payment_ratio",
    "credit_age_ratio",
    "late_payment_rate",
    "employment_stability",
    "loan_intensity",
]

# ── LightGBM 하이퍼파라미터 ───────────────────────────────
LGBM_PARAMS = {
    "n_estimators": 25,
    "max_depth": 3,
    "learning_rate": 0.05,
    "min_child_samples": 30,
    "reg_alpha": 2.0,
    "reg_lambda": 3.0,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "is_unbalance": True,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}

# ── 학습 설정 ─────────────────────────────────────────────
TRAIN_TEST_SPLIT_RATIO = 0.2  # validation 비율

# ── 성능 임계값 ───────────────────────────────────────────
MIN_VALIDATION_AUC = 0.7
MAX_OVERFIT_GAP = 0.10  # train AUC - validation AUC

# ── risk_grade 등급 산정 기준 ──────────────────────────────
RISK_GRADE_THRESHOLDS = [
    (0.0, 0.1, "VERY_LOW"),
    (0.1, 0.25, "LOW"),
    (0.25, 0.5, "MEDIUM"),
    (0.5, 0.75, "HIGH"),
    (0.75, 1.01, "VERY_HIGH"),
]

# ── 입력 검증 규칙 ────────────────────────────────────────
VALIDATION_RULES = {
    "age": {"type": "int", "min": 18, "max": 100},
    "income": {"type": "float", "min_exclusive": 0},
    "employment_years": {"type": "int", "min": 0},
    "loan_amount": {"type": "float", "min_exclusive": 0},
    "loan_term": {"type": "int", "min": 1},
    "credit_history_length": {"type": "int", "min": 0},
    "late_payment_count": {"type": "int", "min": 0},
}

# ── API 서버 설정 ─────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# ── DB 연결 설정 ─────────────────────────────────────────
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://scoring:scoring@localhost:5432/scoring",
)

# SQLite 폴백 (테스트용)
TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL",
    "sqlite:///./test_scoring.db",
)

# ── API Key 인증 설정 ────────────────────────────────────
API_KEYS = [
    k.strip()
    for k in os.getenv("API_KEYS", "test-api-key-1,test-api-key-2").split(",")
    if k.strip()
]

# ── 모델 버전 관리 ───────────────────────────────────────
MODEL_VERSIONS_DIR = MODEL_DIR / "versions"

# ── 데이터 스냅샷 ────────────────────────────────────────
SNAPSHOTS_DIR = DATA_DIR / "snapshots"

# ── Kaggle 데이터 ────────────────────────────────────────
KAGGLE_DATA_DIR = DATA_DIR / "kaggle"
KAGGLE_DATASET = "bpratap/give-me-some-credit"

# ── PSI 기준값 ───────────────────────────────────────────
PSI_THRESHOLDS = {
    "stable": 0.10,
    "warning": 0.25,
}

# ── 판별력 지표 기준값 ───────────────────────────────────
MIN_KS_STATISTIC = 20
MIN_GINI_COEFFICIENT = 0.4

# ── 피처 데이터 유효기간 ────────────────────────────────
CUSTOMER_DATA_FRESHNESS_DAYS = 30

# ── 동의 관련 설정 ──────────────────────────────────────
REQUIRED_CONSENT_TYPES_FOR_PREDICT = [
    "credit_inquiry",
    "personal_info_collection",
]

ALLOWED_CONSENT_TYPES = {
    "credit_inquiry",
    "personal_info_collection",
    "third_party_provision",
    "credit_info_usage",
    "automated_decision",
}

ALLOWED_CONSENT_CHANNELS = {
    "mobile_app",
    "web",
    "branch",
    "call_center",
    "api",
}
