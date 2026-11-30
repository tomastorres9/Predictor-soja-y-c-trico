"""Gráficos de resultados. Los usan entrenar.py y predecir.py; cada función
guarda un PNG.

Colores: paleta categórica validada para daltonismo (los 3 primeros
colores se distinguen entre sí en cualquier combinación).
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

AZUL, NARANJA, VERDE_AGUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA_SUAVE, GRILLA = "#0b0b0b", "#52514e", "#e4e3df"
COLOR_MODELO = {"SVM": AZUL, "Random Forest": NARANJA, "k-NN": VERDE_AGUA}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRILLA, "axes.labelcolor": TINTA_SUAVE,
    "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "text.color": TINTA,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def _grilla(ax, eje="x"):
    ax.grid(axis=eje, color=GRILLA, linewidth=0.8)
    ax.set_axisbelow(True)


def _guardar(fig, ruta, cerrar=True):
    """Guarda el PNG. Con cerrar=False la figura queda abierta para mostrarla
    después en una ventana con plt.show()."""
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    if cerrar:
        plt.close(fig)


def distribucion_clases(y_ent, y_prueba, nombres, ruta):
    """Barras horizontales: plantas por enfermedad en entrenamiento y prueba."""
    clases = y_ent.value_counts().sort_values().index
    ent = y_ent.value_counts()[clases].values
    pru = y_prueba.value_counts().reindex(clases, fill_value=0).values
    pos = np.arange(len(clases))
    alto = 0.38

    fig, ax = plt.subplots(figsize=(9, 6.5))
    b1 = ax.barh(pos + alto / 2, ent, alto - 0.03, color=AZUL, label="Entrenamiento")
    b2 = ax.barh(pos - alto / 2, pru, alto - 0.03, color=NARANJA, label="Prueba")
    for barras in (b1, b2):
        ax.bar_label(barras, padding=3, fontsize=8, color=TINTA_SUAVE)
    ax.set_yticks(pos, [nombres[c] for c in clases])
    ax.set_xlabel("Cantidad de plantas")
    ax.set_title("Cuatro enfermedades concentran más de la mitad de las plantas")
    ax.legend(loc="lower right")
    _grilla(ax)
    _guardar(fig, ruta)


def comparacion_modelos(cv_resultados, y_prueba, predicciones, ruta):
    """F1 macro de cada modelo: validación cruzada (media ± desvío) vs. prueba."""
    modelos = list(cv_resultados)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    
    for i, nombre in enumerate(modelos):
        # Ahora extraemos la media y el desvío del nuevo diccionario
        media = cv_resultados[nombre]["media"]
        desvio = cv_resultados[nombre]["desvio"]
        prueba = f1_score(y_prueba, predicciones[nombre], average="macro")
        
        ax.errorbar(media, i + 0.12, xerr=desvio, fmt="o", color=AZUL, markersize=8,
                    capsize=4, linewidth=2, label="Validación cruzada (media ± desvío)" if i == 0 else None)
        ax.plot(prueba, i - 0.12, "D", color=NARANJA, markersize=8,
                label="Prueba (evaluada una vez)" if i == 0 else None)
        
        ax.annotate(f"{media:.3f}", (media + desvio, i + 0.12), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TINTA_SUAVE)
        ax.annotate(f"{prueba:.3f}", (prueba, i - 0.12), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TINTA_SUAVE)
                    
    ax.set_yticks(range(len(modelos)), modelos)
    ax.set_ylim(-0.6, len(modelos) - 0.4)
    ax.invert_yaxis()
    ax.set_xlabel("F1 macro (1 = perfecto)")
    ax.set_title("Los tres modelos rinden parecido; la prueba da algo menos que la CV")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    _grilla(ax)
    _guardar(fig, ruta)


def f1_por_clase(y_prueba, predicciones, nombres, ruta):
    """Puntos: F1 de cada enfermedad en prueba, un color por modelo."""
    clases = sorted(y_prueba.unique())
    f1 = {m: f1_score(y_prueba, p, labels=clases, average=None)
          for m, p in predicciones.items()}
    orden = np.argsort(f1["SVM"])[::-1]          # de la más fácil a la más difícil
    pos = np.arange(len(clases))

    fig, ax = plt.subplots(figsize=(9, 6.5))
    for k, (modelo, valores) in enumerate(f1.items()):
        ax.scatter(valores[orden], pos + (k - 1) * 0.18, s=46, color=COLOR_MODELO[modelo],
                   edgecolor="white", linewidth=1, label=modelo, zorder=3)
    ax.set_yticks(pos, [nombres[clases[i]] for i in orden])
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.04)
    ax.set_xlabel("F1 en el conjunto de prueba")
    ax.set_title("Las cuatro manchas foliares son las que más se confunden")
    ax.legend(loc="upper left", title="Modelo", title_fontsize=9)
    _grilla(ax)
    _guardar(fig, ruta)


def matriz_confusion(y_prueba, pred, clases, nombres, ruta, cerrar=True):
    # Filtramos las clases para dejar solo las foliares
    clases_hojas = [c for c in clases if nombres[c] not in [
        "podredumbre marrón del tallo", 
        "cancro del tallo (Diaporthe)", 
        "mancha púrpura de la semilla (Cercospora)", 
        "podredumbre carbonosa", 
        "podredumbre por Phytophthora"
    ]]
    
    # Creamos las máscaras para filtrar los datos reales y predichos
    mascara = [y in clases_hojas and p in clases_hojas for y, p in zip(y_prueba, pred)]
    y_prueba_filtrado = [y for y, m in zip(y_prueba, mascara) if m]
    pred_filtrado = [p for p, m in zip(pred, mascara) if m]
    
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ConfusionMatrixDisplay.from_predictions(
        y_prueba_filtrado, pred_filtrado, 
        labels=clases_hojas, 
        display_labels=[nombres[c] for c in clases_hojas],
        cmap="Blues", colorbar=False, xticks_rotation=90, ax=ax)
    ax.set_title("Matriz de confusión del SVM en el conjunto de prueba (solo enfermedades foliares)")
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    _guardar(fig, ruta, cerrar)


def comparacion_sintomas(caso, X_ent, y_ent, primera, segunda, nombres, describir,
                         ruta, n=8):
    """Compara los síntomas del caso con las dos enfermedades mejor puntuadas."""
    filas = []
    for atributo, valor in caso.items():
        p1 = (X_ent.loc[y_ent == primera, atributo] == valor).mean() * 100
        p2 = (X_ent.loc[y_ent == segunda, atributo] == valor).mean() * 100
        filas.append((abs(p1 - p2), describir(atributo, valor), p1, p2))
    filas = sorted(filas, reverse=True)[:n][::-1]     # la diferencia mayor queda arriba
    etiquetas = [f[1] for f in filas]
    p1 = np.array([f[2] for f in filas])
    p2 = np.array([f[3] for f in filas])
    pos = np.arange(len(filas))

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.hlines(pos, np.minimum(p1, p2), np.maximum(p1, p2), color=GRILLA, linewidth=3, zorder=1)
    ax.scatter(p1, pos, s=70, color=AZUL, zorder=3, label=f"{nombres[primera]} (elegida)")
    ax.scatter(p2, pos, s=70, color=NARANJA, zorder=3, label=f"{nombres[segunda]} (segunda)")
    for y, a, b in zip(pos, p1, p2):
        ax.annotate(f"{a:.0f} %", (a, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8, color=TINTA_SUAVE)
        ax.annotate(f"{b:.0f} %", (b, y), xytext=(0, -13), textcoords="offset points",
                    ha="center", fontsize=8, color=TINTA_SUAVE)
    ax.set_yticks(pos, etiquetas)
    ax.set_xlim(-4, 104)
    ax.set_ylim(-0.7, len(filas) - 0.3)
    ax.set_xlabel("% de plantas de entrenamiento con ese mismo síntoma")
    fig.suptitle(f"¿Por qué «{nombres[primera]}» y no «{nombres[segunda]}»?",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    ax.set_title("Síntomas de esta planta donde las dos enfermedades más se diferencian",
                 fontsize=9, fontweight="normal", color=TINTA_SUAVE)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2)
    fig.text(0.01, 0.01, "Comparación descriptiva con los datos de entrenamiento; "
             "no es el cálculo interno del SVM.", fontsize=7.5, color=TINTA_SUAVE)
    _grilla(ax)
    _guardar(fig, ruta, cerrar=False)
    return fig