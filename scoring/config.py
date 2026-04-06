"""
전역 설정 모듈

프로젝트 전반에서 사용되는 설정값을 중앙 집중 관리한다.
하드코딩된 매직 넘버를 방지하고 재현성을 보장한다.

시크릿(API_KEYS, DATABASE_URL)은 환경 변수로만 설정 가능하며,
테스트 환경이 아닌 경우 기본값 없이 fail-fast한다.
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
MAX_OVERFIT_GAP = 0.10  # |train AUC - validation AUC|

# ── 모델 배포 게이트 설정 ─────────────────────────────────
# 프로덕션 모델 학습에 필요한 최소 전체 샘플 수
MIN_TRAINING_SAMPLES = 2000
# 최소 부도 이벤트 건수 (바젤 IRB 및 국내 금융권 실무 기준)
MIN_DEFAULT_EVENTS = 100
# Brier Score 상한 (이 값을 초과하면 예측 확률의 정확도가 불충분)
MAX_BRIER_SCORE = 0.25
# Data leakage 의심 기준: val_auc - train_auc > 이 값이면 경고
DATA_LEAKAGE_GAP = 0.05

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
# 시크릿: 환경 변수 필수. 테스트 시에는 conftest에서 오버라이드.
DATABASE_URL = os.getenv("DATABASE_URL", "")
if not DATABASE_URL:
    # 테스트 환경 감지: pytest 실행 중이거나 TEST_DATABASE_URL이 설정된 경우
    _is_test = "pytest" in os.getenv("_", "") or os.getenv("TEST_DATABASE_URL") or os.getenv("TESTING")
    if _is_test:
        DATABASE_URL = os.getenv("TEST_DATABASE_URL", "sqlite:///./test_scoring.db")
    else:
        raise ValueError(
            "DATABASE_URL environment variable is required in non-test environments. "
            "Set DATABASE_URL to a valid PostgreSQL connection string."
        )

# SQLite 폴백 (테스트용)
TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL",
    "sqlite:///./test_scoring.db",
)

# ── API Key 인증 설정 ────────────────────────────────────
# 시크릿: 환경 변수 필수.
# 테스트 환경에서는 기본 테스트 키를 허용한다.
# 비테스트 환경에서 미설정 시 빈 리스트로 fail-fast (모든 요청 거부).
_api_keys_env = os.getenv("API_KEYS", "")
if _api_keys_env:
    API_KEYS = [k.strip() for k in _api_keys_env.split(",") if k.strip()]
else:
    _is_test = "pytest" in os.getenv("_", "") or os.getenv("TESTING")
    if _is_test:
        API_KEYS = ["test-api-key-1", "test-api-key-2"]
    else:
        API_KEYS = []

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
# 금감원 여신심사 가이드라인: 신용정보 조회일로부터 통상 14~30일을 유효기간으로 인정.
# 상품별로 상이할 수 있으며, 담보대출은 14일, 신용대출은 30일이 통상 기준.
CUSTOMER_DATA_FRESHNESS_DAYS = 30

# ── 동의 관련 설정 ──────────────────────────────────────
REQUIRED_CONSENT_TYPES_FOR_PREDICT = [
    "credit_inquiry",
    "personal_info_collection",
    "automated_decision",  # 신용정보법 제36조의2 선제 대응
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

# ── CORS 설정 ────────────────────────────────────────────
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "*").split(",")
    if o.strip()
]

# ── Rate Limiting 설정 ───────────────────────────────────
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "100"))

# ── Reason Code: 피처별 설명 템플릿 및 신용정보 종류 매핑 ─
FEATURE_DESCRIPTIONS = {
    "age": {
        "name": "나이",
        "category": "신용거래능력 판단정보",
        "increase_desc": "연령대가 부도 확률 증가에 기여하였습니다",
        "decrease_desc": "연령대가 부도 확률 감소에 기여하였습니다",
    },
    "income": {
        "name": "소득",
        "category": "신용거래능력 판단정보",
        "increase_desc": "소득 수준이 부도 확률 증가에 기여하였습니다",
        "decrease_desc": "소득 수준이 양호하여 부도 확률이 감소하였습니다",
    },
    "employment_years": {
        "name": "근속연수",
        "category": "신용거래능력 판단정보",
        "increase_desc": "근속연수가 짧아 부도 확률이 증가하였습니다",
        "decrease_desc": "근속연수가 길어 직업 안정성이 양호하여 부도 확률이 감소하였습니다",
    },
    "loan_amount": {
        "name": "대출금액",
        "category": "신용거래 판단정보",
        "increase_desc": "대출금액이 높아 부도 확률이 증가하였습니다",
        "decrease_desc": "대출금액이 적정하여 부도 확률이 감소하였습니다",
    },
    "loan_term": {
        "name": "대출기간",
        "category": "신용거래 판단정보",
        "increase_desc": "대출기간이 부도 확률 증가에 기여하였습니다",
        "decrease_desc": "대출기간이 부도 확률 감소에 기여하였습니다",
    },
    "credit_history_length": {
        "name": "신용거래기간",
        "category": "신용거래 판단정보",
        "increase_desc": "신용거래기간이 짧아 부도 확률이 증가하였습니다",
        "decrease_desc": "신용거래기간이 길어 부도 확률이 감소하였습니다",
    },
    "late_payment_count": {
        "name": "연체횟수",
        "category": "신용도 판단정보",
        "increase_desc": "연체 이력이 있어 부도 확률이 증가하였습니다",
        "decrease_desc": "연체 이력이 없어 부도 확률이 감소하였습니다",
    },
    "debt_to_income_ratio": {
        "name": "대출금액 대비 소득 비율",
        "category": "신용거래능력 판단정보",
        "increase_desc": "대출금액 대비 소득 비율이 높아 부도 확률이 증가하였습니다",
        "decrease_desc": "대출금액 대비 소득 비율이 양호하여 부도 확률이 감소하였습니다",
    },
    "monthly_payment_ratio": {
        "name": "월 소득 대비 월 상환 비율",
        "category": "신용거래능력 판단정보",
        "increase_desc": "월 상환 부담이 높아 부도 확률이 증가하였습니다",
        "decrease_desc": "월 상환 부담이 적어 부도 확률이 감소하였습니다",
    },
    "credit_age_ratio": {
        "name": "연령 대비 신용거래기간 비율",
        "category": "신용거래 판단정보",
        "increase_desc": "연령 대비 신용거래기간 비율이 부도 확률 증가에 기여하였습니다",
        "decrease_desc": "연령 대비 신용거래기간 비율이 부도 확률 감소에 기여하였습니다",
    },
    "late_payment_rate": {
        "name": "거래기간 대비 연체 빈도",
        "category": "신용도 판단정보",
        "increase_desc": "연체 빈도가 높아 부도 확률이 증가하였습니다",
        "decrease_desc": "연체 빈도가 낮아 부도 확률이 감소하였습니다",
    },
    "employment_stability": {
        "name": "고용 안정성",
        "category": "신용거래능력 판단정보",
        "increase_desc": "고용 안정성이 낮아 부도 확률이 증가하였습니다",
        "decrease_desc": "고용 안정성이 높아 부도 확률이 감소하였습니다",
    },
    "loan_intensity": {
        "name": "대출 집중도",
        "category": "신용거래 판단정보",
        "increase_desc": "월 상환 규모가 높아 부도 확률이 증가하였습니다",
        "decrease_desc": "월 상환 규모가 적정하여 부도 확률이 감소하였습니다",
    },
}

CREDIT_INFO_CATEGORIES = [
    "신용거래 판단정보",
    "신용도 판단정보",
    "신용거래능력 판단정보",
]

# ── 데이터 보유 기간 정책 ────────────────────────────────
# 주의: 실제 삭제/아카이빙 배치 구현은 후속 과제.
# 이 설정은 정책 정의 목적이며, 현 단계에서 자동 삭제는 수행하지 않는다.
# ── 백테스팅 설정 ────────────────────────────────────────────

# 데이터 분할 비율
BACKTEST_SPLIT_RATIOS = {
    "t0_train": 0.70,
    "t1_backtest": 0.15,
    "t2_backtest": 0.15,
}

# 백테스트 데이터 경로
BACKTEST_T1_PATH = DATA_DIR / "backtest_t1.csv"
BACKTEST_T2_PATH = DATA_DIR / "backtest_t2.csv"
KAGGLE_TRANSFORMED_PATH = DATA_DIR / "kaggle_transformed.csv"

# 백테스팅 리포트 출력 경로
BACKTEST_REPORTS_DIR = DATA_DIR / "backtest_reports"

# 중간 시점 시뮬레이션 확률 (부도 고객 기준)
BACKTEST_INTERIM_DEFAULT_RATES = {
    "3m": 0.30,   # 12m 부도 고객 중 30%가 3m 시점에 이미 연체
    "6m": 0.60,   # 12m 부도 고객 중 60%가 6m 시점에 이미 연체
    "12m": 1.00,  # Kaggle default 값 그대로
}

# 관측 기간 목록
BACKTEST_OBSERVATION_PERIODS = ["3m", "6m", "12m"]

# 판별력 하락 경고 기준값
BACKTEST_AUC_WARNING_THRESHOLD = 0.05   # AUC 5% 이상 하락 시 '주의'
BACKTEST_AUC_CRITICAL_THRESHOLD = 0.10  # AUC 10% 이상 하락 시 '재학습 권고'

# PSI 기반 판정은 기존 PSI_THRESHOLDS 재사용
# PSI < 0.10: 안정 / 0.10~0.25: 주의 / >= 0.25: 재학습 권고

DATA_RETENTION_POLICY = {
    "prediction_logs": {
        "retention_years": 5,
        "description": "금감원 감사 대응을 위한 최소 보유 기간",
        "action": "archive_then_delete",  # 후속 구현
    },
    "consent_logs": {
        "retention_years": 10,
        "description": "신용정보법상 동의 이력 보유 기간 (동의 철회 후 기산)",
        "action": "archive_then_delete",  # 후속 구현
    },
    "customers": {
        "retention_years": 5,
        "description": "비활성화 후 보유 기간. 물리 삭제 아닌 논리 삭제 적용",
        "action": "logical_delete",  # 후속 구현
    },
    "customer_histories": {
        "retention_years": 5,
        "description": "고객 변경 이력. customers와 동일 기간 보유",
        "action": "archive_then_delete",  # 후속 구현
    },
}
