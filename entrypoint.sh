#!/bin/bash
set -e

echo "=== Waiting for PostgreSQL ==="
# PostgreSQL 연결 대기
DB_READY=0
for i in $(seq 1 30); do
    if python -c "
import psycopg2
try:
    conn = psycopg2.connect('${DATABASE_URL}')
    conn.close()
    exit(0)
except:
    exit(1)
" 2>/dev/null; then
        echo "PostgreSQL is ready!"
        DB_READY=1
        break
    fi
    echo "Waiting for PostgreSQL... ($i/30)"
    sleep 2
done

if [ "$DB_READY" -ne 1 ]; then
    echo "ERROR: PostgreSQL 연결 실패 (30회 재시도 초과). 종료합니다."
    exit 1
fi

echo "=== Running DB migrations ==="
cd /app
# Alembic 마이그레이션 실행 (PostgreSQL 환경에서만)
if echo "${DATABASE_URL}" | grep -q "postgresql"; then
    python -c "
from alembic.config import Config
from alembic import command
import os

cfg = Config('/app/alembic/alembic.ini')
cfg.set_main_option('sqlalchemy.url', os.environ.get('DATABASE_URL', ''))
try:
    command.upgrade(cfg, 'head')
    print('Migration completed successfully')
except Exception as e:
    print(f'Migration skipped or failed: {e}')
    # 테이블 직접 생성 폴백
    from scoring.db.connection import get_engine
    from scoring.db.models import Base
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    print('Tables created via SQLAlchemy fallback')
"
fi

echo "=== Preparing model ==="
python -c "
from pathlib import Path
import logging
logging.basicConfig(level=logging.INFO)

model_path = Path('/app/model/model.pkl')

if model_path.exists():
    print('Model already exists, skipping training')
else:
    # 모델이 없을 때만 데이터 확보 + 학습
    train_data_path = Path('/app/data/train.csv')
    if not train_data_path.exists():
        try:
            from scoring.services.kaggle_data_service import download_kaggle_data, transform_kaggle_data
            csv_path = download_kaggle_data()
            transform_kaggle_data(str(csv_path))
            print('Kaggle data downloaded and transformed successfully')
        except Exception as e:
            print(f'Kaggle data unavailable ({e}), generating synthetic data')
            from scoring.ml.data_generator import generate_training_data
            generate_training_data(str(train_data_path))
    else:
        print(f'Training data already exists: {train_data_path}')

    print('Training model...')
    from scoring.scripts.train import main
    main()
"

echo "=== Starting API server ==="
exec uvicorn scoring.api.app:app --host 0.0.0.0 --port 8000
