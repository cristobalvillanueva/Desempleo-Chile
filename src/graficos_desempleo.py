from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"

SERIE_PATH = PROC_DIR / "serie_historica_modelo.csv"
COMP_PATH = PROC_DIR / "comparativas_desempleo.csv"


def _limpiar_ejes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def graficar_serie_y_proyeccion(df_serie: pd.DataFrame, out_path: Path) -> None:
    df = df_serie.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)

    obs = df[df["segmento"].isin(["train", "test"])]
    proy = df[df["segmento"] == "proyeccion"]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))

    ax.plot(
        obs["fecha"],
        obs["tasa_desempleo"],
        label="Desempleo real (%)",
        color="#1f4e78",
        linewidth=2.2,
    )
    ax.plot(
        obs["fecha"],
        obs["tasa_modelo"],
        label="Modelo Ridge Δu (%)",
        color="#e67e22",
        linewidth=1.5,
        linestyle="--",
        alpha=0.85,
    )

    if not proy.empty:
        ultimo_obs = obs.iloc[[-1]]
        fecha_corte = ultimo_obs["fecha"].iloc[0]
        val_corte = float(ultimo_obs["tasa_desempleo"].iloc[0])

        ax.axvline(
            x=fecha_corte,
            color="#6c757d",
            linestyle=":",
            linewidth=1.3,
            label="Último dato observado",
        )
        ax.scatter(
            [fecha_corte],
            [val_corte],
            color="#1f4e78",
            s=40,
            zorder=5,
        )

        # Enlace punteado desde el último observado hacia el primer mes proyectado
        primer_proy = proy.iloc[[0]]
        ax.plot(
            [fecha_corte, primer_proy["fecha"].iloc[0]],
            [val_corte, float(primer_proy["tasa_modelo"].iloc[0])],
            color="#2e8b57",
            linestyle=":",
            linewidth=1.8,
        )

        # Tramo proyectado en línea continua con marcadores
        ax.plot(
            proy["fecha"],
            proy["tasa_modelo"],
            label="Proyección (%)",
            color="#2e8b57",
            linewidth=2.3,
            marker="o",
            markersize=6.5,
            zorder=6,
        )

        for _, fila_p in proy.iterrows():
            f_p = fila_p["fecha"]
            v_p = float(fila_p["tasa_modelo"])
            ax.annotate(
                f"{v_p:.2f}%",
                xy=(f_p, v_p),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1e6b3f",
            )

    ax.set_title(
        "Tasa de Desempleo en Chile: Serie Histórica, Modelo y Proyección",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Tasa de desempleo (%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    _limpiar_ejes(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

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
    colores = ["#7f8c8d", "#4a90e2", "#1f4e78"]

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    barras = ax.bar(etiquetas, valores, width=0.48, color=colores)

    for barra, val in zip(barras, valores):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            val + 0.12,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#222222",
        )

    subtitulo = (
        f"Último mes vs prom. 3m: {dif_3m:+.2f} pp  |  "
        f"Variación interanual (YoY): {dif_yoy:+.2f} pp"
    )
    ax.set_title(
        f"Comparativas de Desempleo al {ultimo_fecha}\n{subtitulo}",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Tasa de desempleo (%)")
    ax.set_ylim(0, max(valores) * 1.20)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    _limpiar_ejes(ax)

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

    print("Gráficos actualizados en:")
    print(" -", out_serie)
    print(" -", out_comp)
    