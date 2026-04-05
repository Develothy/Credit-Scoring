"""
data_loader 단위 테스트

SPEC 검증 계획에 명시된 data_loader 테스트:
- CSV 로드 성공
- 컬럼 검증
- 빈 파일 처리
- customer_id 제외 확인
- 수치형 타입 검증
"""

import os
import tempfile

import pytest

from scoring.config import REQUIRED_COLUMNS, TARGET_COLUMN


class TestLoadData:
    """data_loader.load_data() 단위 테스트"""

    def test_load_valid_csv(self):
        """정상 CSV 로드 시 DataFrame 반환, customer_id 제거 확인"""
        from scoring.ml.data_loader import load_data
        from scoring.ml.data_generator import generate_training_data

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            tmp_path = f.name
        try:
            generate_training_data(tmp_path)
            df = load_data(tmp_path)
            assert len(df) == 1000
            assert "customer_id" not in df.columns
            assert TARGET_COLUMN in df.columns
        finally:
            os.unlink(tmp_path)

    def test_customer_id_excluded(self):
        """반환된 DataFrame에 customer_id가 없어야 한다"""
        from scoring.ml.data_loader import load_data
        from scoring.ml.data_generator import generate_training_data

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            tmp_path = f.name
        try:
            generate_training_data(tmp_path)
            df = load_data(tmp_path)
            assert "customer_id" not in df.columns
        finally:
            os.unlink(tmp_path)

    def test_all_required_columns_except_customer_id(self):
        """customer_id를 제외한 필수 컬럼이 모두 존재해야 한다"""
        from scoring.ml.data_loader import load_data
        from scoring.ml.data_generator import generate_training_data

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            tmp_path = f.name
        try:
            generate_training_data(tmp_path)
            df = load_data(tmp_path)
            expected = [c for c in REQUIRED_COLUMNS if c != "customer_id"]
            for col in expected:
                assert col in df.columns, f"필수 컬럼 '{col}' 누락"
        finally:
            os.unlink(tmp_path)

    def test_missing_column_raises_value_error(self):
        """필수 컬럼 누락 시 ValueError 발생"""
        from scoring.ml.data_loader import load_data

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
            f.write("age,income\n30,50000\n")
            tmp_path = f.name
        try:
            with pytest.raises(ValueError, match="필수 컬럼"):
                load_data(tmp_path)
        finally:
            os.unlink(tmp_path)

    def test_empty_csv_raises_value_error(self):
        """빈 CSV(헤더만 존재) 시 ValueError 발생"""
        from scoring.ml.data_loader import load_data

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
            f.write(",".join(REQUIRED_COLUMNS) + "\n")
            tmp_path = f.name
        try:
            with pytest.raises(ValueError, match="빈 DataFrame"):
                load_data(tmp_path)
        finally:
            os.unlink(tmp_path)

    def test_nonexistent_file_raises(self):
        """존재하지 않는 파일 시 에러 발생"""
        from scoring.ml.data_loader import load_data

        with pytest.raises(Exception):
            load_data("/nonexistent/path/to/data.csv")

    def test_non_numeric_column_raises_value_error(self):
        """수치형이어야 하는 컬럼에 문자열이 있으면 ValueError 발생"""
        from scoring.ml.data_loader import load_data

        header = ",".join(REQUIRED_COLUMNS)
        row = "C1,abc,50000,5,10000,36,10,0,0"
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
            f.write(header + "\n" + row + "\n")
            tmp_path = f.name
        try:
            with pytest.raises(ValueError, match="numeric"):
                load_data(tmp_path)
        finally:
            os.unlink(tmp_path)

    def test_returned_dataframe_has_numeric_types(self):
        """반환된 DataFrame의 모든 피처 컬럼이 numeric 타입이어야 한다"""
        import pandas as pd
        from scoring.ml.data_loader import load_data
        from scoring.ml.data_generator import generate_training_data

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            tmp_path = f.name
        try:
            generate_training_data(tmp_path)
            df = load_data(tmp_path)
            for col in df.columns:
                assert pd.api.types.is_numeric_dtype(df[col]), (
                    f"컬럼 '{col}'이 numeric 타입이 아닙니다: {df[col].dtype}"
                )
        finally:
            os.unlink(tmp_path)
