# Modelación y Proyección de la Tasa de Desempleo en Chile

Proyecto de análisis macroeconómico y *machine learning* aplicado al pronóstico de la tasa de desempleo en Chile utilizando indicadores oficiales del Banco Central de Chile (actividad económica, política monetaria, inflación y tipo de cambio). El diseño prioriza el modelado en variaciones mensuales, la regularización para mitigar multicolinealidad y la validación temporal estricta sin fuga de información futura.

## Síntesis de Coyuntura y Proyección
* **Nivel observado (`2026-10-01`):** `9.98%`, equivalente a `+0.17 pp` respecto al promedio trimestral reciente (`9.81%`) y `+1.53 pp` frente a doce meses atrás (`2025-10-01`, `8.45%`).
* **Proyección recursiva (`Ridge` sobre $\Delta u_t$):** Estimaciones de `9.87%` para `2026-11-01` y `10.09%` para `2026-12-01`, manteniendo la tasa en torno al umbral de `10%`.

## Metodología y Evaluación Fuera de Muestra
* **Especificación en variaciones:** Se modela $\Delta u_t = u_t - u_{t-1}$ y se reconstruye el nivel como $\hat{u}_t = u_{t-1} + \widehat{\Delta u}_t$, evitando la dependencia excesiva del nivel rezagado y facilitando la interpretación económica.
* **Variables rezagadas y regularización:** Se emplean 8 rezagos (`delta_u_lag1`, `delta_u_lag2`, `imacec_var12_lag1`, `imacec_var12_lag2`, `tpm_diff1_lag1`, `tpm_diff1_lag2`, `ipc_lag1` y `usd_var1m_lag1`) con `StandardScaler` y estimación `Ridge`, seleccionando `alpha` mediante `TimeSeriesSplit`.
* **Desempeño en ventana de 12 meses:**
  * *Walk-forward* expansivo: `MAE 0.169 pp` y `RMSE 0.231 pp`.
  * Corte fijo (`alpha = 30.0`): `MAE 0.177 pp` y `RMSE 0.235 pp`.
  * *Baseline* ingenuo (`lag1`): `MAE 0.194 pp` y `RMSE 0.254 pp`.
* **Lectura económica:** Destacan la persistencia de corto plazo en los cambios del desempleo (`delta_u_lag1 = +0.1348`) y la asociación negativa con la variación interanual rezagada del Imacec (`imacec_var12_lag1 = -0.0877`). Las trayectorias recursivas dependen de supuestos base en variables exógenas futuras y muestran sensibilidad ante shocks macroeconómicos atípicos.

## Estructura del Repositorio
* [reports/informe_desempleo.md](reports/informe_desempleo.md): Informe de coyuntura, metodología, evaluación y riesgos.
* [reports/figures/comparativas_recientes.png](reports/figures/comparativas_recientes.png): Comparación frente al promedio reciente y registro interanual.
* [reports/figures/serie_historica_y_proyeccion.png](reports/figures/serie_historica_y_proyeccion.png): Serie histórica, ajuste del modelo y proyección.
* `src/fetch_bcch.py`: Descarga y consulta de series macroeconómicas desde el Banco Central de Chile.
* `src/train_model.py`: Construcción de rezagos, validación `TimeSeriesSplit` / *walk-forward* y evaluación frente al *baseline*.
* `src/graficos_desempleo.py`: Generación de gráficos de coyuntura y resultados.
