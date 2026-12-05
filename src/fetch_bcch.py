import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

BCCH_USER = os.getenv("BCCH_USER")
BCCH_PASSWORD = os.getenv("BCCH_PASSWORD")

API_URL = "https://si3.bcentral.cl/SieteRestWS/SieteRestWS.ashx"


def consultar_serie(serie_id: str, first_date: str = "2010-01-01", last_date: str = "2026-12-01") -> dict:
    if not BCCH_USER or not BCCH_PASSWORD:
        raise ValueError("Faltan BCCH_USER o BCCH_PASSWORD en el archivo .env")

    params = {
        "user": BCCH_USER,
        "pass": BCCH_PASSWORD,
        "firstdate": first_date,
        "lastdate": last_date,
        "timeseries": serie_id,
        "function": "GetSeries",
    }
    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def serie_a_dataframe(data: dict, nombre_columna: str = "valor") -> pd.DataFrame:
    obs = data.get("Series", {}).get("Obs", [])
    df = pd.DataFrame(obs)
    if df.empty:
        return pd.DataFrame(columns=["fecha", nombre_columna, "statusCode"])

    df["fecha"] = pd.to_datetime(df["indexDateString"], format="%d-%m-%Y", errors="coerce")
    df[nombre_columna] = pd.to_numeric(df["value"], errors="coerce")
    df = df[["fecha", nombre_columna, "statusCode"]].dropna(subset=["fecha"]).sort_values("fecha")
    return df.reset_index(drop=True)


def a_mensual_promedio(df: pd.DataFrame, col: str) -> pd.DataFrame:
    df_clean = df.dropna(subset=[col]).copy()
    df_clean["fecha"] = df_clean["fecha"].dt.to_period("M").dt.to_timestamp()
    return df_clean.groupby("fecha", as_index=False)[col].mean()


if __name__ == "__main__":
    series_cfg = {
        "tasa_desempleo": ("F049.DES.TAS.INE9.10.M", "mensual"),
        "imacec": ("F032.IMC.IND.Z.Z.EP18.Z.Z.0.M", "mensual"),
        "ipc_var_mensual": ("F074.IPC.VAR.Z.EP23.C.M", "mensual"),
        "usd_clp": ("F073.TCO.PRE.Z.D", "diaria"),
        "tpm": ("F022.TPM.TIN.D001.NO.Z.D", "diaria"),
    }

    dfs_mensuales = []
    for col, (code, freq) in series_cfg.items():
        raw = consultar_serie(code, first_date="2013-01-01", last_date="2026-12-01")
        df_tmp = serie_a_dataframe(raw, nombre_columna=col)
        if freq == "diaria":
            df_m = a_mensual_promedio(df_tmp, col)
        else:
            df_m = df_tmp[["fecha", col]].dropna(subset=[col]).copy()
            df_m["fecha"] = df_m["fecha"].dt.to_period("M").dt.to_timestamp()
        dfs_mensuales.append(df_m)

    df_final = dfs_mensuales[0]
    for nxt in dfs_mensuales[1:]:
        df_final = pd.merge(df_final, nxt, on="fecha", how="outer")

    df_final = df_final.sort_values("fecha").reset_index(drop=True)

    out_dir = BASE_DIR / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dataset_mensual.csv"
    df_final.to_csv(out_path, index=False)

    print("Guardado en:", out_path)
    print("Dimensiones:", df_final.shape)
    print("Nulos por columna:\n", df_final.isna().sum())
    print("\nÚltimas 6 filas:\n", df_final.tail(6))
