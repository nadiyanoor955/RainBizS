"""SQLite connection helpers: initialisation, transactions and backups."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from src.database.models import SCHEMA_SQL
from src.utils.config import PATHS


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else PATHS.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def transaction(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> Path:
    """Create all tables if they do not exist (idempotent)."""
    path = Path(db_path) if db_path else PATHS.db_path
    with transaction(path) as conn:
        conn.executescript(SCHEMA_SQL)
    return path


def db_exists_with_data(db_path: Path | str | None = None) -> bool:
    path = Path(db_path) if db_path else PATHS.db_path
    if not path.exists():
        return False
    try:
        with transaction(path) as conn:
            n = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE name='products'").fetchone()[0]
            if not n:
                return False
            return conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] > 0
    except sqlite3.Error:
        return False


def backup_database(db_path: Path | str | None = None, dest_dir: Path | None = None) -> Path:
    """Consistent online backup using the SQLite backup API. Returns the backup file path."""
    src_path = Path(db_path) if db_path else PATHS.db_path
    dest_dir = dest_dir or PATHS.backups
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = dest_dir / f"rainbiz_{stamp}.db"
    n = 1
    while dest.exists():  # never overwrite an earlier backup taken within the same second
        dest = dest_dir / f"rainbiz_{stamp}_{n}.db"
        n += 1
    src = connect(src_path)
    dst = sqlite3.connect(str(dest))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return dest


def restore_database(backup_file: Path | str, db_path: Path | str | None = None) -> None:
    """Replace the live DB with a backup (a safety backup of the current DB is made first)."""
    path = Path(db_path) if db_path else PATHS.db_path
    if path.exists():  # safety copy of what is about to be overwritten (next to a non-default DB, e.g. in tests)
        backup_database(path, None if path == PATHS.db_path else path.parent)
    src = sqlite3.connect(str(backup_file))
    dst = connect(path)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
