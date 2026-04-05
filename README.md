# 개인 신용 부도 예측 시스템 (CSS 모델)

개인 고객의 인구통계, 소득, 대출, 신용이력 데이터를 기반으로 부도 확률(PD, Probability of Default)을 예측하는 신용평점 시스템(CSS)이다. LightGBM + SHAP 기반으로 부도 확률 예측과 함께 개별 예측 설명을 제공한다. PostgreSQL 기반 피처 스토어/이력 관리, Docker Compose 인프라를 포함하는 엔드투엔드 시스템이다.

## 아키텍처

```
[클라이언트] --HTTP/API Key--> [FastAPI 서버] --SQLAlchemy--> [PostgreSQL]
                                    |
                          [LightGBM + SHAP]
                                    |
                          [model/versions/]
```

### 주요 모듈

| 모듈 | 역할 |
|---|---|
| `src/app.py` | FastAPI 서버, 예측/모델관리/감사 API |
| `src/auth.py` | API Key 인증 미들웨어 |
| `src/trainer.py` | 모델 학습/평가 (KS/Gini/AR 포함) |
| `src/predictor.py` | 예측 수행 (SHAP 기여도) |
| `src/preprocessor.py` | 전처리/피처 엔지니어링 |
| `src/monitoring.py` | PSI 계산 유틸리티 |
| `src/db/` | SQLAlchemy 엔진/ORM 모델 |
| `src/repositories/` | DB CRUD 계층 |
| `src/services/` | 모델 버전관리, Kaggle 데이터 서비스 |

## 실행 방법

### Docker Compose (권장)

```bash
docker-compose up --build
```

- API 서버: http://localhost:8000
- PostgreSQL: localhost:5432
- Alembic 마이그레이션 자동 실행
- 학습 데이터 없으면 자동 생성/학습

### 로컬 실행

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 모델 학습
python train.py

# 3. API 서버 실행
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

## API 엔드포인트

### POST /predict (API Key 필수)
```bash
curl -X POST http://localhost:8000/predict \
  -H "X-API-Key: test-api-key-1" \
  -H "Content-Type: application/json" \
  -d '{"age": 35, "income": 50000, "employment_years": 5, "loan_amount": 10000, "loan_term": 36, "credit_history_length": 10, "late_payment_count": 0}'
```

### GET /health (인증 불필요)
```bash
curl http://localhost:8000/health
```

### GET /models (API Key 필수)
```bash
curl -H "X-API-Key: test-api-key-1" http://localhost:8000/models
```

### POST /models/{version}/activate (API Key 필수)
```bash
curl -X POST -H "X-API-Key: test-api-key-1" http://localhost:8000/models/v1/activate
```

### GET /predictions/history (API Key 필수)
```bash
curl -H "X-API-Key: test-api-key-1" \
  "http://localhost:8000/predictions/history?customer_id=CUST_001&limit=10"
```

## 환경 변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `DATABASE_URL` | `postgresql://scoring:scoring@localhost:5432/scoring` | DB 연결 문자열 |
| `API_HOST` | `0.0.0.0` | API 바인딩 호스트 |
| `API_PORT` | `8000` | API 포트 |
| `API_KEYS` | `test-api-key-1,test-api-key-2` | 허용된 API Key (쉼표 구분) |

## 피처 설명

### 원본 피처 (7개)
| 피처 | 타입 | 설명 | 금감원 CSS 영역 |
|---|---|---|---|
| age | INT | 나이 (18~100) | 인구통계 |
| income | FLOAT | 월 소득 | 상환능력 |
| employment_years | INT | 근속연수 | 직업안정성 |
| loan_amount | FLOAT | 대출 금액 | 대출구조 |
| loan_term | INT | 대출 기간 (월) | 대출구조 |
| credit_history_length | INT | 신용거래 기간 (년) | 신용거래기간 |
| late_payment_count | INT | 연체 횟수 | 연체정보 |

### 파생 피처 (6개)
| 피처 | 산출 공식 | 금감원 CSS 영역 |
|---|---|---|
| debt_to_income_ratio | loan_amount / income | 상환능력 |
| monthly_payment_ratio | (loan_amount / loan_term) / (income / 12) | 상환능력 |
| credit_age_ratio | credit_history_length / age | 신용거래기간 |
| late_payment_rate | late_payment_count / credit_history_length | 연체정보 |
| employment_stability | employment_years / (age - 18) | 직업안정성 |
| loan_intensity | loan_amount / loan_term | 대출구조 |

## 판별력 지표

| 지표 | 기준값 |
|---|---|
| Validation AUC | >= 0.7 |
| KS 통계량 | >= 20 |
| Gini 계수 | >= 0.4 |
| 과적합 갭 | <= 0.10 |

## 피처 수집 방식 비교 (PoC vs 실운영)

| 항목 | 현재 (PoC) | 실운영 |
|------|-----------|--------|
| 피처 소스 | customers 테이블 (수동 등록) | 외부 API 자동 수집 |
| 소득 정보 | PUT /customers로 직접 입력 | 국세청/코어뱅킹 API |
| 연체 정보 | PUT /customers로 직접 입력 | KCB/NICE 신용정보 API |
| 대출 정보 | PUT /customers로 직접 입력 | 코어뱅킹 시스템 API |
| 근속연수 | PUT /customers로 직접 입력 | 4대보험/재직증명 API |
| 신용거래 기간 | PUT /customers로 직접 입력 | KCB/NICE 신용정보 API |
| 갱신 주기 | 수동 (30일 초과 시 갱신 요구) | 실시간~일 단위 자동 갱신 |
| 갱신 방식 | PUT /customers/{id} 호출 | FeatureCollector가 외부 API 호출 후 자동 저장 |
| predict 요청 | POST /predict {customer_id} | POST /predict {customer_id} (동일) |

## 테스트 실행

```bash
python -m pytest tests/ -v
```

## DB 마이그레이션

```bash
# Alembic 마이그레이션 (PostgreSQL)
python -m src.scripts.migrate_db upgrade head

# 롤백
python -m src.scripts.migrate_db downgrade -1
```

## Kaggle 데이터 연동

```bash
# Kaggle API로 다운로드 + 전처리
python -m src.scripts.download_kaggle_data

# 이미 다운로드된 파일 사용
python -m src.scripts.download_kaggle_data --skip-download
```
