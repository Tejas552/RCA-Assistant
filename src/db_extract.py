"""
Pulls deviation records directly from the SQL data warehouse that mirrors
SAP QM tables (SAP.ZQMS_DEVIATION), instead of relying on a manually
exported Excel file.

Returns a pandas DataFrame -- nothing is written to disk here. This lets
rca_ingest.py consume live data the same way it previously consumed an
Excel file, just skipping the file entirely.

Credentials come from config/rca_config.yaml's `database:` section --
never hardcode them here.
"""
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text


def get_deviation_dataframe(db_cfg: dict) -> pd.DataFrame:
    """Connect to the SQL server and return deviation records for the
    configured plant as a DataFrame.

    db_cfg is expected to have these keys (see config/rca_config.yaml):
        driver, server, database, username, password, table, plant
    """
    required = ["driver", "server", "database", "username", "password", "table", "plant"]
    missing = [k for k in required if not db_cfg.get(k)]
    if missing:
        raise ValueError(
            f"Missing database config values: {missing}. "
            "Fill in the `database:` section of rca_config.yaml."
        )

    conn_str = (
        f"Driver={db_cfg['driver']}; "
        f"Server={db_cfg['server']}; "
        f"Database={db_cfg['database']}; "
        f"UID={db_cfg['username']}; "
        f"PWD={db_cfg['password']}; "
        f"Encrypt=yes; TrustServerCertificate=no;"
    )
    quoted = quote_plus(conn_str)
    target_connection = f"mssql+pyodbc:///?odbc_connect={quoted}"
    engine = create_engine(target_connection)

    # Table name comes from trusted config (not user input) so it's safe to
    # interpolate directly -- SQL identifiers can't be parameterized anyway.
    # The plant filter value IS parameterized, since that's a data value.
    query = text(f"SELECT * FROM {db_cfg['table']} WHERE Plant = :plant")
    df = pd.read_sql(query, con=engine, params={"plant": db_cfg["plant"]})
    return df


def load_deviation_df(cfg: dict, paths: dict) -> pd.DataFrame:
    """Shared entry point used by rca_ingest.py, rca_trends.py, and
    rca_chat.py -- reads cfg['data_source']['type'] ('sql' or 'excel',
    defaults to 'excel' for backward compatibility) and returns the
    deviation DataFrame accordingly, printing a short status line either way.
    """
    source_type = cfg.get("data_source", {}).get("type", "excel")

    if source_type == "sql":
        print("Pulling deviation records directly from SQL (SAP.ZQMS_DEVIATION)...")
        df = get_deviation_dataframe(cfg["database"])
        print(f"Loaded {len(df)} deviation records from SQL.")
    else:
        print(f"Reading {paths['deviation_excel']} ...")
        df = pd.read_excel(paths["deviation_excel"])
        print(f"Loaded {len(df)} deviation records.")

    return df
