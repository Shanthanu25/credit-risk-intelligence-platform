"""
query_runner.py
───────────────
Execute validated SQL queries against an in-memory SQLite database
populated from the application_train.csv DataFrame.

Usage
-----
    from src.talk_to_data.query_runner import QueryRunner
    import pandas as pd

    df = pd.read_csv("data/application_train.csv")
    qr = QueryRunner(df)
    result = qr.run("SELECT COUNT(*) AS n FROM applications WHERE TARGET=1")
    print(result)
    # → {'data': [{'n': 24825}], 'columns': ['n'], 'row_count': 1, 'error': ''}
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import sqlalchemy
from sqlalchemy.pool import StaticPool

from src.utils.logger import get_logger

logger = get_logger(__name__)

_MAX_ROWS_RETURNED = 500  # hard cap for UI safety


class QueryRunner:
    """Manages an in-memory SQLite engine loaded with the applications table."""

    def __init__(self, df: pd.DataFrame):
        """
        Parameters
        ----------
        df : pd.DataFrame
            The loaded application_train DataFrame.
        """
        self._engine = sqlalchemy.create_engine(
            "sqlite:///:memory:",
            future=True,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        self._load_table(df)

    def _load_table(self, df: pd.DataFrame) -> None:
        logger.info(f"Loading {len(df):,} rows into in-memory SQLite …")
        # Write in chunks to avoid memory spikes
        with self._engine.begin() as conn:
            df.to_sql(
                "applications",
                con=conn,
                if_exists="replace",
                index=False,
                chunksize=10_000,
            )
        logger.info("SQLite table 'applications' ready.")

    def run(self, sql: str) -> dict[str, Any]:
        """
        Execute SQL and return results.

        Returns
        -------
        dict:
            data      – list of row dicts
            columns   – list of column names
            row_count – int
            error     – str (empty string on success)
        """
        try:
            with self._engine.connect() as conn:
                result = conn.execute(sqlalchemy.text(sql))
                columns = list(result.keys())
                rows = result.fetchmany(_MAX_ROWS_RETURNED)
                data = [dict(zip(columns, row)) for row in rows]

            return {
                "data": data,
                "columns": columns,
                "row_count": len(data),
                "error": "",
            }
        except Exception as e:
            logger.error(f"Query execution error: {e}\nSQL: {sql}")
            return {
                "data": [],
                "columns": [],
                "row_count": 0,
                "error": str(e),
            }

    def to_dataframe(self, sql: str) -> pd.DataFrame | None:
        """Run SQL and return result as a pandas DataFrame."""
        result = self.run(sql)
        if result["error"]:
            return None
        if not result["data"]:
            return pd.DataFrame(columns=result["columns"])
        return pd.DataFrame(result["data"])

    def schema_info(self) -> pd.DataFrame:
        """Return column names and types for the applications table."""
        with self._engine.connect() as conn:
            result = conn.execute(sqlalchemy.text("PRAGMA table_info(applications)"))
            rows = result.fetchall()
        return pd.DataFrame(rows, columns=["cid", "name", "type", "notnull", "dflt", "pk"])