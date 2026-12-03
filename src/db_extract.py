"""
Pulls records directly from the SQL data warehouse that mirrors SAP QM
tables, instead of relying on manually exported Excel files. Supports
multiple tables (deviation, CAPA, change control, ...) as configured under
database.datasets in rca_config.yaml.

Returns pandas DataFrames -- nothing is written to disk here.

Credentials come from config/rca_config.yaml's `database:` section --
never hardcode them here.
"""
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text


def _build_engine(db_cfg: dict):
    required = ["driver", "server", "database", "username", "password"]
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
    return create_engine(f"mssql+pyodbc:///?odbc_connect={quoted}")


def get_table_dataframe(db_cfg: dict, table: str, plant: str) -> pd.DataFrame:
    """Pull one table, filtered by plant, as a DataFrame."""
    engine = _build_engine(db_cfg)
    # Table name comes from trusted config, not user input, so it's safe to
    # interpolate directly -- SQL identifiers can't be parameterized anyway.
    # The plant value IS parameterized, since that's a data value.
    query = text(f"SELECT * FROM {table} WHERE Plant = :plant")
    return pd.read_sql(query, con=engine, params={"plant": plant})


def get_all_dataset_dataframes(db_cfg: dict) -> dict:
    """Pull every table listed under database.datasets. Returns
    {dataset_name: DataFrame}."""
    datasets = db_cfg.get("datasets")
    if not datasets:
        raise ValueError("No datasets configured under database.datasets in rca_config.yaml")

    dfs = {}
    for ds in datasets:
        print(f"Pulling '{ds['name']}' from SQL ({ds['table']})...")
        df = get_table_dataframe(db_cfg, ds["table"], db_cfg["plant"])
        print(f"  Loaded {len(df)} records for '{ds['name']}'.")
        dfs[ds["name"]] = df
    return dfs


def load_all_dataframes(cfg: dict, paths: dict) -> dict:
    """Shared entry point used by rca_ingest.py and rca_chat.py. Reads
    cfg['data_source']['type'] ('sql' or 'excel', defaults to 'excel') and
    returns {dataset_name: DataFrame} accordingly.

    In 'excel' mode, only a single dataset named 'deviation' is supported
    (backward compatibility) -- multi-dataset requires 'sql' mode.
    """
    source_type = cfg.get("data_source", {}).get("type", "excel")

    if source_type == "sql":
        return get_all_dataset_dataframes(cfg["database"])
    else:
        print(f"Reading {paths['deviation_excel']} ...")
        df = pd.read_excel(paths["deviation_excel"])
        print(f"Loaded {len(df)} deviation records.")
        return {"deviation": df}


def get_dataset_descriptions(cfg: dict) -> dict:
    """Returns {dataset_name: description} for routing prompts. Falls back
    to a generic description for excel mode's single 'deviation' dataset."""
    if cfg.get("data_source", {}).get("type") == "sql":
        return {ds["name"]: ds.get("description", ds["name"]) for ds in cfg["database"]["datasets"]}
    return {"deviation": "GMP deviations -- what went wrong, investigations, root causes"}
