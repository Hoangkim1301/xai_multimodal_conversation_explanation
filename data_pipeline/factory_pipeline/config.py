"""Settings from environment variables, with `data_pipeline/.env` as a fallback."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_env_file(ROOT / ".env")

DATA_DIR = Path(os.environ.get("PIPELINE_DATA_DIR") or ROOT / "data").resolve()
SOURCE_DIR = DATA_DIR / "source"
MODEL_DIR = DATA_DIR / "model"
EXPORT_DIR = DATA_DIR / "export"
WAREHOUSE_PATH = Path(os.environ.get("DUCKDB_PATH") or DATA_DIR / "warehouse.duckdb")
LAKE_URI = os.environ.get("LAKE_URI") or (DATA_DIR / "lake").as_posix()

# Empty means "no broker": scoring then runs exactly as before, nothing is published.
RABBITMQ_URL = os.environ.get("RABBITMQ_URL", "")

MYSQL = {
    "host": os.environ.get("MYSQL_HOST", "127.0.0.1"),
    "port": int(os.environ.get("MYSQL_PORT", "3307")),
    "database": os.environ.get("MYSQL_DATABASE", "factory"),
    "user": os.environ.get("MYSQL_USER", "factory"),
    "password": os.environ.get("MYSQL_PASSWORD", "factory-local"),
}
