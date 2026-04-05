"""
DB 마이그레이션 실행 CLI 스크립트

사용법:
    python -m scoring.scripts.migrate_db upgrade head
    python -m scoring.scripts.migrate_db downgrade -1
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DB 마이그레이션")
    parser.add_argument("command", choices=["upgrade", "downgrade"], help="마이그레이션 방향")
    parser.add_argument("revision", nargs="?", default="head", help="대상 리비전 (기본: head)")
    args = parser.parse_args()

    try:
        from alembic import command
        from alembic.config import Config

        alembic_cfg = Config(str(Path(__file__).resolve().parent.parent.parent / "alembic" / "alembic.ini"))

        if args.command == "upgrade":
            logger.info("DB 마이그레이션 upgrade: %s", args.revision)
            command.upgrade(alembic_cfg, args.revision)
        else:
            logger.info("DB 마이그레이션 downgrade: %s", args.revision)
            command.downgrade(alembic_cfg, args.revision)

        logger.info("마이그레이션 완료")

    except Exception as e:
        logger.error("마이그레이션 실패: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
