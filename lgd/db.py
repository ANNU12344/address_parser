"""
Reading the LGD tables from the database (READ ONLY, nothing is written).

The tables are read once per process and kept in memory (get_data()).
Database settings come from the .env file (see db_config.py).
"""
import threading
import time

from db_config import get_db_config

from .index import LgdData
from .settings import RETRY_AFTER_SEC, STATE_CODE

# One query per LGD table. Only the columns that are needed.
# "%s" is filled with STATE_CODE (only the district table has a state column;
# names of other states are dropped later because their district is unknown).
QUERIES = {
    "district":           "select district_code, name_en from lgd_district where state_code = %s",
    "sub_district":       "select sub_district_code, district_code, name_en from lgd_sub_district",
    "block":              "select block_code, district_code, name_en from lgd_block",
    "village":            "select village_code, sub_district_code, name_en, pin_code from lgd_village",
    "village_block":      "select village_code, block_code from lgd_village_block",
    "local_body":         "select local_body_code, category, type_name, name_en from lgd_local_body",
    "village_local_body": "select village_code, local_body_code from lgd_village_local_body",
    "ward":               "select ward_code, local_body_code, name_en from lgd_ward",
    "ward_coverage":      "select ward_code, sub_district_code from lgd_ward_coverage",
}


def load_rows():
    """Run every query and return {table key: list of rows}.

    Only active rows are read (is_active is true, or empty).
    """
    import psycopg      # imported here, so the parser still works without the driver

    rows = {}
    with psycopg.connect(**get_db_config()) as conn:
        conn.read_only = True                       # safety: this connection can never write
        with conn.cursor() as cur:
            for key, sql in QUERIES.items():
                joiner = " and " if " where " in sql else " where "
                params = (STATE_CODE,) if "%s" in sql else None
                cur.execute(sql + joiner + "coalesce(is_active, true)", params)
                rows[key] = cur.fetchall()
    return rows


# ---------------------------------------------------------------------------
# Cache: the data is loaded once and shared by every request (thread safe).
# ---------------------------------------------------------------------------
_data = None            # LgdData, once loaded
_error = None           # last error message, if the load failed
_error_at = 0.0         # when the last load failed
_lock = threading.Lock()


def get_data():
    """Return (LgdData, None) or (None, error message).

    The first call reads the database. If that fails (database down, wrong
    .env, no driver) the error is returned and the database is tried again
    only after RETRY_AFTER_SEC seconds.
    """
    global _data, _error, _error_at
    if _data is not None:                           # fast path: already loaded
        return _data, None

    with _lock:                                     # only one thread loads
        may_retry = _error is None or time.time() - _error_at > RETRY_AFTER_SEC
        if _data is None and may_retry:
            try:
                _data, _error = LgdData(load_rows()), None
            except Exception as e:                  # the address parser keeps working without LGD
                _error, _error_at = f"{type(e).__name__}: {e}", time.time()
    return _data, _error
