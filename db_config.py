"""
Database settings, read from the .env file next to this file
(or from real environment variables, which win over .env).

.env needs:
    DB_HOST=...
    DB_PORT=5432
    DB_NAME=...
    DB_USER=...
    DB_PASSWORD=...

No values are written in the code. See .env.example.
"""
import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent / ".env"
REQUIRED = ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD")


def load_env(path=ENV_FILE):
    """Read KEY=VALUE lines of .env into os.environ (an existing variable is kept)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def get_db_config():
    """psycopg.connect(**get_db_config()). Raises if a setting is missing."""
    load_env()
    missing = [k for k in REQUIRED if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"missing in .env: {', '.join(missing)} (see .env.example)")
    return dict(
        host=os.environ["DB_HOST"],
        port=int(os.environ.get("DB_PORT", "5432")),
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        connect_timeout=int(os.environ.get("DB_CONNECT_TIMEOUT", "10")),
    )
