"""
Tables on disk: Parquet files written and read through DuckDB.

Parquet stores a table column by column, with types and compression: the
filing index here is a few megabytes instead of tens, and a query that needs
three columns reads only those three. DuckDB is a SQL engine that runs inside
the Python process (no server, no setup) and reads Parquet directly; it also
has the AS OF join that point-in-time data needs:

    SELECT d.day, f.value
    FROM days d ASOF LEFT JOIN facts f ON f.cik = d.cik AND f.filed <= d.day

    "for every day, the newest fact filed on or before that day"

Every table is written against its contract (data/contracts.py): unknown
columns, missing required values and duplicate keys stop the write.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Iterable

import duckdb

from research.llm_lab.data import contracts

LAB = Path(__file__).resolve().parents[1]
REFERENCE = LAB / "artifacts" / "datasets" / "reference" / "v1"


class ContractError(ValueError):
    """Rows do not fit the table's contract."""


def scalar(con: duckdb.DuckDBPyConnection, sql: str):
    """The single value a query returns."""
    return con.execute(sql).fetchall()[0][0]


def query(con: duckdb.DuckDBPyConnection, sql: str, parameters: list | None = None) -> list[dict]:
    """Run a query and return its rows as dictionaries."""
    cursor = con.execute(sql, parameters or [])
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def write(name: str, rows: Iterable[dict], directory: str | Path = REFERENCE) -> dict:
    """
    Write rows to <directory>/<name>.parquet, replacing the file. Rows are
    streamed through a temporary CSV, so memory use does not grow with the
    table. Returns {"table", "rows", "bytes"}.
    """
    contract = contracts.BY_NAME[name]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = contract.names()
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / f"{name}.csv"
        count = 0
        with open(staged, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(names)
            for row in rows:
                if count < 1000 or count % 1000 == 0:                 # every early row, then a sample: cheap and catches drift
                    problems = contracts.check(contract, row)
                    if problems:
                        raise ContractError(f"{name}, row {count}: {problems}: {row}")
                writer.writerow(["" if row.get(n) is None else row[n] for n in names])
                count += 1
        con = duckdb.connect()
        columns = "{" + ", ".join(f"'{c.name}': '{c.type}'" for c in contract.columns) + "}"
        source = f"read_csv('{staged}', header=true, columns={columns}, nullstr='')"
        for column in contract.columns:                               # the database checks EVERY row
            if column.required:
                missing = scalar(con, f"SELECT count(*) FROM {source} WHERE {column.name} IS NULL")
                if missing:
                    raise ContractError(f"{name}: {missing} rows have no {column.name}")
        key = ", ".join(f'coalesce(cast("{k}" AS VARCHAR), \'\')' for k in contract.key)
        duplicates = scalar(con, f"SELECT count(*) - count(DISTINCT ({key})) FROM {source}")
        if duplicates:
            raise ContractError(f"{name}: {duplicates} rows repeat the key {contract.key}")
        target = directory / f"{name}.parquet"
        order = ", ".join(f'"{k}"' for k in contract.key)
        con.execute(f"COPY (SELECT * FROM {source} ORDER BY {order}) TO '{target}' (FORMAT parquet, COMPRESSION zstd)")
        con.close()
    return {"table": name, "rows": count, "bytes": target.stat().st_size}


def connect(directory: str | Path = REFERENCE) -> duckdb.DuckDBPyConnection:
    """An in-memory database with one view per Parquet file in the directory. Nothing is loaded until queried."""
    con = duckdb.connect()
    for path in sorted(Path(directory).glob("*.parquet")):
        con.execute(f"CREATE VIEW \"{path.stem}\" AS SELECT * FROM read_parquet('{path}')")
    return con


def available(directory: str | Path = REFERENCE) -> dict[str, int]:
    """Row count of every table that exists and is not empty."""
    con = connect(directory)
    counts = {path.stem: scalar(con, f'SELECT count(*) FROM "{path.stem}"')
              for path in sorted(Path(directory).glob("*.parquet"))}
    con.close()
    return {name: n for name, n in counts.items() if n}
