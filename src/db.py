"""Tiny SQLite helpers. Every dataset lives in one file: data/research.db."""
import sqlite3

import pandas as pd

from config import DB_PATH


def connect():
    return sqlite3.connect(DB_PATH)


def write_df(df: pd.DataFrame, table: str, if_exists: str = "replace") -> None:
    con = connect()
    try:
        df.to_sql(table, con, if_exists=if_exists, index=False)
    finally:
        con.close()


def read_sql(query: str, params=()) -> pd.DataFrame:
    con = connect()
    try:
        return pd.read_sql_query(query, con, params=params)
    finally:
        con.close()


def table_exists(name: str) -> bool:
    if not DB_PATH.exists():
        return False
    con = connect()
    try:
        cur = con.execute("select name from sqlite_master where type='table' and name=?", (name,))
        return cur.fetchone() is not None
    finally:
        con.close()


def replace_rows(table: str, new: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    """Delete rows whose key_cols values appear in `new`, then append `new`. Returns the whole table.
    Used so each loader replaces only its own rows (e.g. key_cols=['symbol', 'source'])."""
    if table_exists(table):
        old = read_sql(f"select * from {table}")
        for c in key_cols:
            if c not in old:
                old[c] = None
        keys = set(map(tuple, new[key_cols].astype(str).drop_duplicates().values))
        mask = old[key_cols].astype(str).apply(tuple, axis=1).isin(keys)
        merged = pd.concat([old[~mask], new], ignore_index=True)
    else:
        merged = new
    write_df(merged, table)
    return merged
