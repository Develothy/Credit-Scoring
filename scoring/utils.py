"""
공용 유틸리티 함수

여러 모듈에서 공통으로 사용하는 헬퍼 함수를 제공한다.
"""

import hashlib
from pathlib import Path


def compute_file_hash(path: Path) -> str:
    """
    파일의 SHA-256 해시를 계산한다.

    Args:
        path: 해시를 계산할 파일 경로

    Returns:
        SHA-256 해시 문자열 (hex)
    """
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()
