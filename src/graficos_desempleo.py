from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"

SERIE_PATH = PROC_DIR / "serie_historica_modelo.csv"
COMP_PATH = PROC_DIR / "comparativas_desempleo.csv"


def graficar_serie_y_proyeccion(df_serie: pd.DataFrame, out_path: Path) -> None:
    df = df_serie.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)

    obs = df[df["segmento"].isin(["train", "test"])]
    proy = df[df["segmento"] == "proyeccion"]

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        obs["fecha"],
        obs["tasa_desempleo"],
        label="Desempleo real (%)",
        linewidth=2.0,
    )
    ax.plot(
        obs["fecha"],
        obs["tasa_modelo"],
        label="Modelo Ridge Δu (%)",
        linewidth=1.5,
        linestyle="--",
        alpha=0.85,
    )

    if not proy.empty:
        ultimo_obs = obs.iloc[[-1]]
        tramo_proy = pd.concat([ultimo_obs, proy], ignore_index=True)

        ax.plot(
            tramo_proy["fecha"],
            tramo_proy["tasa_modelo"],
            label="Proyección (%)",
            linewidth=2.2,
            marker="o",
        )
        ax.axvline(
            x=ultimo_obs["fecha"].iloc[0],
            linestyle=":",
            linewidth=1.3,
            label="Último dato observado",
        )

    ax.set_title("Tasa de Desempleo en Chile: Serie Histórica, Modelo y Proyección")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Tasa de desempleo (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def graficar_comparativas(df_comp: pd.DataFrame, out_path: Path) -> None:
    fila = df_comp.iloc[0]

    ultimo_fecha = str(fila["ultimo_mes_observado"])
    anio_ant_fecha = str(fila["mes_anio_anterior"])

    val_ultimo = float(fila["tasa_ultimo_mes"])
    val_3m = float(fila["promedio_ultimos_3m"])
    val_yoy = float(fila["tasa_anio_anterior"])

    dif_3m = float(fila["dif_vs_prom_3m_pp"])
    dif_yoy = float(fila["dif_interanual_pp"])

    etiquetas = [
        f"Año anterior\n({anio_ant_fecha})",
        "Promedio\núltimos 3 meses",
        f"Último mes\n({ultimo_fecha})",
    ]
    valores = [val_yoy, val_3m, val_ultimo]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    barras = ax.bar(etiquetas, valores, width=0.5)

    for barra, val in zip(barras, valores):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            val + 0.08,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    subtitulo = (
        f"Último mes vs prom. 3m: {dif_3m:+.2f} pp  |  "
        f"Variación interanual (YoY): {dif_yoy:+.2f} pp"
    )
    ax.set_title(f"Comparativas de Desempleo al {ultimo_fecha}\n{subtitulo}", fontsize=11)
    ax.set_ylabel("Tasa de desempleo (%)")
    ax.set_ylim(0, max(valores) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_serie = pd.read_csv(SERIE_PATH)
    df_comp = pd.read_csv(COMP_PATH)

    out_serie = FIG_DIR / "serie_historica_y_proyeccion.png"
    out_comp = FIG_DIR / "comparativas_recientes.png"

    graficar_serie_y_proyeccion(df_serie, out_serie)
    graficar_comparativas(df_comp, out_comp)

    print("Gráficos guardados en:")
    print(" -", out_serie)
    print(" -", out_comp)
    