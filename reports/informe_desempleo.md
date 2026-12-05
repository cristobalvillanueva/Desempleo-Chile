# Coyuntura del Desempleo en Chile: Modelación en Variaciones ($\Delta u_t$) y Proyección

## 1. Resumen Ejecutivo
Al **2026-10-01**, el desempleo observado llegó a **9.98%**, ubicándose **+0.17 pp** sobre el promedio de los últimos 3 meses (**9.81%**) y **+1.53 pp** sobre **2025-10-01** (**8.45%**). En proyección recursiva con `Ridge` sobre $\Delta u_t$, el modelo estima **9.87%** para **2026-11-01** y **10.09%** para **2026-12-01**.

![Comparativas recientes de desempleo](figures/comparativas_recientes.png)

## 2. Metodología y Validación
Modelamos la variación mensual ($\Delta u_t = u_t - u_{t-1}$) con **8 rezagos** (`delta_u_lag1`, `delta_u_lag2`, `imacec_var12_lag1`, `imacec_var12_lag2`, `tpm_diff1_lag1`, `tpm_diff1_lag2`, `ipc_lag1`, `usd_var1m_lag1`), `StandardScaler` y `Ridge` con `alpha` seleccionado vía `TimeSeriesSplit`.

- **Test fijo (12 meses, `alpha = 30.0`):** `MAE 0.177 pp` y `RMSE 0.235 pp` vs *baseline* (`MAE 0.194 pp`, `RMSE 0.254 pp`).
- ***Walk-forward* expansivo:** `MAE 0.169 pp` y `RMSE 0.231 pp` vs *baseline* (`MAE 0.194 pp`, `RMSE 0.254 pp`).

## 3. Interpretación Económica y Riesgos
- **Inercia / persistencia (`delta_u_lag1 = +0.1348`):** Parte del movimiento mensual del desempleo tiende a arrastrarse al mes siguiente.
- **Actividad económica (`imacec_var12_lag1 = -0.0877`):** Mayor crecimiento interanual rezagado del Imacec se asocia con menores variaciones al alza del desempleo.
- **Supuestos y riesgos:** La proyección recursiva depende de supuestos base en variables exógenas futuras y de la estabilidad de parámetros frente a shocks atípicos; con el nivel cerca del **10%**, conviene distinguir factores estacionales, composición/participación laboral y enfriamiento de demanda.

![Serie histórica, ajuste del modelo y proyección](figures/serie_historica_y_proyeccion.png)
