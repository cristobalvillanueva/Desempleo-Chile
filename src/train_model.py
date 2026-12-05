from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "dataset_mensual.csv"

FEATURE_COLS = [
    "delta_u_lag1",
    "delta_u_lag2",
    "imacec_var12_lag1",
    "imacec_var12_lag2",
    "ipc_lag1",
    "usd_var1m_lag1",
    "tpm_diff1_lag1",
    "tpm_diff1_lag2",
]


def cargar_dataset_limpio() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)

    columnas_modelo = [
        "tasa_desempleo",
        "imacec",
        "ipc_var_mensual",
        "usd_clp",
        "tpm",
    ]
    return df.dropna(subset=columnas_modelo).copy()


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    df_feat = df.copy()

    # Objetivo: variación mensual de la tasa de desempleo (pp)
    df_feat["delta_desempleo"] = df_feat["tasa_desempleo"].diff(1)

    # Transformaciones económicas sencillas
    df_feat["imacec_var12"] = df_feat["imacec"].pct_change(12) * 100.0
    df_feat["usd_clp_var1m"] = df_feat["usd_clp"].pct_change(1) * 100.0
    df_feat["tpm_diff1"] = df_feat["tpm"].diff(1)

    # Rezagos cortos y acotados (evita inflar columnas y sobreajustar)
    df_feat["delta_u_lag1"] = df_feat["delta_desempleo"].shift(1)
    df_feat["delta_u_lag2"] = df_feat["delta_desempleo"].shift(2)
    df_feat["imacec_var12_lag1"] = df_feat["imacec_var12"].shift(1)
    df_feat["imacec_var12_lag2"] = df_feat["imacec_var12"].shift(2)
    df_feat["ipc_lag1"] = df_feat["ipc_var_mensual"].shift(1)
    df_feat["usd_var1m_lag1"] = df_feat["usd_clp_var1m"].shift(1)
    df_feat["tpm_diff1_lag1"] = df_feat["tpm_diff1"].shift(1)
    df_feat["tpm_diff1_lag2"] = df_feat["tpm_diff1"].shift(2)

    # Conservamos tasa_desempleo_lag1 para reconstruir nivel y comparar baseline
    df_feat["tasa_desempleo_lag1"] = df_feat["tasa_desempleo"].shift(1)

    cols_utiles = ["fecha", "tasa_desempleo", "tasa_desempleo_lag1", "delta_desempleo"] + FEATURE_COLS
    return df_feat[cols_utiles].dropna().reset_index(drop=True)


def seleccionar_alpha_tscv(X_train: pd.DataFrame, y_train: pd.Series, alphas: list[float]) -> float:
    tscv = TimeSeriesSplit(n_splits=5)
    mejor_alpha = alphas[0]
    mejor_mae = float("inf")

    for alpha in alphas:
        errores_fold = []
        for tr_idx, val_idx in tscv.split(X_train):
            pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            pred_val = pipe.predict(X_train.iloc[val_idx])
            errores_fold.append(mean_absolute_error(y_train.iloc[val_idx], pred_val))

        mae_cv = float(np.mean(errores_fold))
        if mae_cv < mejor_mae:
            mejor_mae = mae_cv
            mejor_alpha = alpha

    return mejor_alpha


def generar_proyeccion_futura(
    df_model_limpio: pd.DataFrame,
    df_raw_completo: pd.DataFrame,
    mejor_alpha: float,
    pasos_futuros: int = 2,
) -> pd.DataFrame:
    """
    Proyecta hacia adelante de forma recursiva usando la predicción previa
    como rezago de desempleo y tomando usd_clp/tpm si ya existen en el CSV
    (o repitiendo el último valor observado como supuesto base sencillo).
    """
    df_work = df_model_limpio.sort_values("fecha").reset_index(drop=True).copy()
    proyecciones = []

    for _ in range(pasos_futuros):
        df_tmp = construir_features(df_work)

        X_hist = df_tmp[FEATURE_COLS].iloc[:-1]
        y_hist_delta = df_tmp["delta_desempleo"].iloc[:-1]
        X_next = df_tmp[FEATURE_COLS].iloc[[-1]]
        u_prev = float(df_tmp["tasa_desempleo_lag1"].iloc[-1])

        pipe = make_pipeline(StandardScaler(), Ridge(alpha=mejor_alpha))
        pipe.fit(X_hist, y_hist_delta)
        delta_pred = float(pipe.predict(X_next)[0])
        u_pred = u_prev + delta_pred

        ultima_fecha = df_work["fecha"].iloc[-1]
        proxima_fecha = (ultima_fecha + pd.offsets.MonthBegin(1)).to_period("M").to_timestamp()

        fila_raw = df_raw_completo[df_raw_completo["fecha"] == proxima_fecha]
        if not fila_raw.empty and pd.notna(fila_raw["usd_clp"].iloc[0]) and pd.notna(fila_raw["tpm"].iloc[0]):
            usd_next = float(fila_raw["usd_clp"].iloc[0])
            tpm_next = float(fila_raw["tpm"].iloc[0])
        else:
            usd_next = float(df_work["usd_clp"].iloc[-1])
            tpm_next = float(df_work["tpm"].iloc[-1])

        imacec_next = float(df_work["imacec"].iloc[-1])
        ipc_next = float(df_work["ipc_var_mensual"].iloc[-1])

        nueva_fila = {
            "fecha": proxima_fecha,
            "tasa_desempleo": u_pred,
            "imacec": imacec_next,
            "ipc_var_mensual": ipc_next,
            "usd_clp": usd_next,
            "tpm": tpm_next,
        }
        df_work = pd.concat([df_work, pd.DataFrame([nueva_fila])], ignore_index=True)

        proyecciones.append({
            "fecha": proxima_fecha.strftime("%Y-%m-%d"),
            "desempleo_base_prev": round(u_prev, 2),
            "delta_proyectado_pp": round(delta_pred, 2),
            "desempleo_proyectado": round(u_pred, 2),
            "usd_clp": round(usd_next, 2),
            "tpm": round(tpm_next, 2),
        })

    return pd.DataFrame(proyecciones)


def evaluar_walk_forward(
    df_feat: pd.DataFrame,
    horizonte_eval: int = 12,
    alphas: list[float] | None = None,
) -> tuple[pd.DataFrame, float, float, float, float]:
    """
    Evalúa el modelo reestimándolo mes a mes (ventana expansiva) sobre los
    últimos `horizonte_eval` meses, seleccionando alpha con TimeSeriesSplit
    solo sobre los datos disponibles hasta cada instante.
    """
    if alphas is None:
        alphas = [1.0, 5.0, 15.0, 30.0, 60.0, 100.0]

    inicio_eval = len(df_feat) - horizonte_eval
    filas_eval = []

    for idx in range(inicio_eval, len(df_feat)):
        tr_df = df_feat.iloc[:idx]
        row_test = df_feat.iloc[[idx]]

        X_tr = tr_df[FEATURE_COLS]
        y_tr_delta = tr_df["delta_desempleo"]
        X_te = row_test[FEATURE_COLS]

        y_real = float(row_test["tasa_desempleo"].iloc[0])
        u_prev = float(row_test["tasa_desempleo_lag1"].iloc[0])

        alpha_step = seleccionar_alpha_tscv(X_tr, y_tr_delta, alphas)
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha_step))
        pipe.fit(X_tr, y_tr_delta)

        delta_pred = float(pipe.predict(X_te)[0])
        u_pred = u_prev + delta_pred

        filas_eval.append({
            "fecha": row_test["fecha"].iloc[0].strftime("%Y-%m-%d"),
            "alpha_usado": alpha_step,
            "real": round(y_real, 2),
            "baseline": round(u_prev, 2),
            "wf_ridge": round(u_pred, 2),
            "error_wf": round(y_real - u_pred, 2),
        })

    df_wf = pd.DataFrame(filas_eval)
    mae_base = mean_absolute_error(df_wf["real"], df_wf["baseline"])
    rmse_base = np.sqrt(mean_squared_error(df_wf["real"], df_wf["baseline"]))
    mae_wf = mean_absolute_error(df_wf["real"], df_wf["wf_ridge"])
    rmse_wf = np.sqrt(mean_squared_error(df_wf["real"], df_wf["wf_ridge"]))

    return df_wf, mae_base, rmse_base, mae_wf, rmse_wf


def generar_serie_historica_y_comparativas(
    df_feat: pd.DataFrame,
    df_proy: pd.DataFrame,
    mejor_alpha: float,
    horizonte_test: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construye una tabla histórica unificada (ajustes dentro de muestra + test
    fuera de muestra + proyección futura) y calcula comparativas clave:
    último mes vs promedio últimos 3 meses y variación interanual (YoY).
    """
    train = df_feat.iloc[:-horizonte_test]
    test = df_feat.iloc[-horizonte_test:]

    pipe = make_pipeline(StandardScaler(), Ridge(alpha=mejor_alpha))
    pipe.fit(train[FEATURE_COLS], train["delta_desempleo"])

    pred_train = train["tasa_desempleo_lag1"].values + pipe.predict(train[FEATURE_COLS])
    pred_test = test["tasa_desempleo_lag1"].values + pipe.predict(test[FEATURE_COLS])

    df_hist = pd.DataFrame({
        "fecha": df_feat["fecha"].dt.strftime("%Y-%m-%d"),
        "tasa_desempleo": np.round(df_feat["tasa_desempleo"].values, 2),
        "tasa_modelo": np.round(np.concatenate([pred_train, pred_test]), 2),
        "segmento": ["train"] * len(train) + ["test"] * len(test),
    })
    df_hist["error_pp"] = np.round(df_hist["tasa_desempleo"] - df_hist["tasa_modelo"], 2)

    # Anexamos proyección futura
    df_proy_unida = pd.DataFrame({
        "fecha": df_proy["fecha"],
        "tasa_desempleo": np.nan,
        "tasa_modelo": df_proy["desempleo_proyectado"],
        "segmento": ["proyeccion"] * len(df_proy),
        "error_pp": np.nan,
    })
    df_unificado = pd.concat([df_hist, df_proy_unida], ignore_index=True)

    # Comparativas sobre datos reales observados
    df_real = df_feat[["fecha", "tasa_desempleo"]].copy().sort_values("fecha").reset_index(drop=True)
    ultimo_dato = df_real.iloc[-1]
    fecha_ultimo = ultimo_dato["fecha"]
    val_ultimo = float(ultimo_dato["tasa_desempleo"])

    prom_3m = float(df_real.iloc[-3:]["tasa_desempleo"].mean())
    diff_3m = val_ultimo - prom_3m

    fecha_anio_pasado = (fecha_ultimo - pd.DateOffset(years=1)).to_period("M").to_timestamp()
    fila_yoy = df_real[df_real["fecha"] == fecha_anio_pasado]
    if not fila_yoy.empty:
        val_yoy = float(fila_yoy["tasa_desempleo"].iloc[0])
        diff_yoy = val_ultimo - val_yoy
    else:
        val_yoy = np.nan
        diff_yoy = np.nan

    df_comp = pd.DataFrame([{
        "ultimo_mes_observado": fecha_ultimo.strftime("%Y-%m-%d"),
        "tasa_ultimo_mes": round(val_ultimo, 2),
        "promedio_ultimos_3m": round(prom_3m, 2),
        "dif_vs_prom_3m_pp": round(diff_3m, 2),
        "mes_anio_anterior": fecha_anio_pasado.strftime("%Y-%m-%d"),
        "tasa_anio_anterior": round(val_yoy, 2) if pd.notna(val_yoy) else np.nan,
        "dif_interanual_pp": round(diff_yoy, 2) if pd.notna(diff_yoy) else np.nan,
    }])

    return df_unificado, df_comp

if __name__ == "__main__":
    df_model = cargar_dataset_limpio()
    df_feat = construir_features(df_model)

    horizonte_test = 12
    train = df_feat.iloc[:-horizonte_test]
    test = df_feat.iloc[-horizonte_test:]

    X_train, y_train_delta = train[FEATURE_COLS], train["delta_desempleo"]
    X_test = test[FEATURE_COLS]

    y_test_nivel = test["tasa_desempleo"].values
    u_prev_test = test["tasa_desempleo_lag1"].values

    # Baseline ingenuo en nivel: u_t = u_{t-1}
    pred_baseline = u_prev_test
    mae_base = mean_absolute_error(y_test_nivel, pred_baseline)
    rmse_base = np.sqrt(mean_squared_error(y_test_nivel, pred_baseline))

    # Selección de alpha por validación cruzada temporal solo en train
    alphas_candidatos = [1.0, 5.0, 15.0, 30.0, 60.0, 100.0]
    mejor_alpha = seleccionar_alpha_tscv(X_train, y_train_delta, alphas_candidatos)

    modelo = make_pipeline(
        StandardScaler(),
        Ridge(alpha=mejor_alpha),
    )
    modelo.fit(X_train, y_train_delta)
    pred_delta_test = modelo.predict(X_test)
    pred_nivel = u_prev_test + pred_delta_test

    mae_mod = mean_absolute_error(y_test_nivel, pred_nivel)
    rmse_mod = np.sqrt(mean_squared_error(y_test_nivel, pred_nivel))

    print(f"Filas train: {len(train)} | Filas test: {len(test)} | Features: {len(FEATURE_COLS)}")
    print(f"Mejor alpha (TimeSeriesSplit en train): {mejor_alpha}")
    print(f"Baseline (lag1) -> MAE: {mae_base:.3f} pp | RMSE: {rmse_base:.3f} pp")
    print(f"Ridge Δu       -> MAE: {mae_mod:.3f} pp | RMSE: {rmse_mod:.3f} pp")

    comparacion = pd.DataFrame({
        "fecha": test["fecha"].dt.strftime("%Y-%m-%d"),
        "real": np.round(y_test_nivel, 2),
        "baseline": np.round(pred_baseline, 2),
        "ridge_delta": np.round(pred_nivel, 2),
        "error": np.round(y_test_nivel - pred_nivel, 2),
    })
    print("\nComparación en test:\n", comparacion.to_string(index=False))

    # Paso 1: Proyección hacia adelante
    df_raw_completo = pd.read_csv(DATA_PATH, parse_dates=["fecha"]).sort_values("fecha").reset_index(drop=True)
    df_proy = generar_proyeccion_futura(df_model, df_raw_completo, mejor_alpha=mejor_alpha, pasos_futuros=2)
    out_proy = BASE_DIR / "data" / "processed" / "proyeccion_desempleo.csv"
    df_proy.to_csv(out_proy, index=False)

    print("\nProyección futura guardada en:", out_proy)
    print(df_proy.to_string(index=False))

    # Paso 2: Coeficientes estandarizados del modelo Ridge
    coef_ridge = modelo.named_steps["ridge"].coef_
    intercept_ridge = float(modelo.named_steps["ridge"].intercept_)

    df_coefs = pd.DataFrame({
        "variable": FEATURE_COLS,
        "coef_estandarizado": np.round(coef_ridge, 4),
        "magnitud_abs": np.round(np.abs(coef_ridge), 4),
    }).sort_values("magnitud_abs", ascending=False)

    print(f"\nIntercepto (delta promedio estandarizado): {intercept_ridge:.4f}")
    print("Coeficientes estandarizados (ordenados por importancia):")
    print(df_coefs[["variable", "coef_estandarizado"]].to_string(index=False))

    # Paso 3: Evaluación walk-forward con reestimación mes a mes
    df_wf, mae_wf_base, rmse_wf_base, mae_wf, rmse_wf = evaluar_walk_forward(
        df_feat,
        horizonte_eval=horizonte_test,
        alphas=alphas_candidatos,
    )
    print("\n--- Paso 3: Walk-Forward (reestimación mes a mes) ---")
    print(f"Baseline (lag1) -> MAE: {mae_wf_base:.3f} pp | RMSE: {rmse_wf_base:.3f} pp")
    print(f"Walk-Forward Δu -> MAE: {mae_wf:.3f} pp | RMSE: {rmse_wf:.3f} pp")
    print(df_wf.to_string(index=False))


# Paso 4: Serie histórica + proyección y comparativas clave
    df_serie_hist, df_comp = generar_serie_historica_y_comparativas(
        df_feat,
        df_proy,
        mejor_alpha=mejor_alpha,
        horizonte_test=horizonte_test,
    )
    out_hist = BASE_DIR / "data" / "processed" / "serie_historica_modelo.csv"
    out_comp = BASE_DIR / "data" / "processed" / "comparativas_desempleo.csv"
    df_serie_hist.to_csv(out_hist, index=False)
    df_comp.to_csv(out_comp, index=False)

    print("\n--- Paso 4: Comparativas Clave ---")
    print(df_comp.to_string(index=False))
    print("\nSerie histórica + proyección guardada en:", out_hist)
    