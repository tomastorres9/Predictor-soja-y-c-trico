"""Gráficos de resultados de entrenar_citricos.py; cada función guarda un PNG.
(Mismos gráficos que en la parte de soja, más dos propios de las fotos.)

Colores: paleta categórica validada para daltonismo (los 3 primeros
colores se distinguen entre sí en cualquier combinación).
"""
import cv2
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


def distribucion_clases(y_ent, y_prueba, nombres, ruta,
                        titulo="Fotos por clase en entrenamiento y prueba"):
    """Barras horizontales: fotos por clase en entrenamiento y prueba."""
    clases = y_ent.value_counts().sort_values().index
    ent = y_ent.value_counts()[clases].values
    pru = y_prueba.value_counts().reindex(clases, fill_value=0).values
    pos = np.arange(len(clases))
    alto = 0.38

    fig, ax = plt.subplots(figsize=(8, 3.8))
    b1 = ax.barh(pos + alto / 2, ent, alto - 0.03, color=AZUL, label="Entrenamiento")
    b2 = ax.barh(pos - alto / 2, pru, alto - 0.03, color=NARANJA, label="Prueba")
    for barras in (b1, b2):
        ax.bar_label(barras, padding=3, fontsize=8, color=TINTA_SUAVE)
    ax.set_yticks(pos, [nombres[c] for c in clases])
    ax.set_xlabel("Cantidad de fotos")
    ax.set_title(titulo)
    ax.legend(loc="lower right")
    _grilla(ax)
    _guardar(fig, ruta)


def comparacion_modelos(cv_resultados, y_prueba, predicciones, ruta,
                        titulo="F1 de cada modelo: validación cruzada y prueba"):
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
    ax.set_title(titulo)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    _grilla(ax)
    _guardar(fig, ruta)


def f1_por_clase(y_prueba, predicciones, nombres, ruta,
                 titulo="F1 de cada clase en el conjunto de prueba"):
    """Puntos: F1 de cada enfermedad en prueba, un color por modelo."""
    clases = sorted(y_prueba.unique())
    f1 = {m: f1_score(y_prueba, p, labels=clases, average=None)
          for m, p in predicciones.items()}
    orden = np.argsort(f1["SVM"])[::-1]          # de la más fácil a la más difícil
    pos = np.arange(len(clases))

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (modelo, valores) in enumerate(f1.items()):
        ax.scatter(valores[orden], pos + (k - 1) * 0.18, s=46, color=COLOR_MODELO[modelo],
                   edgecolor="white", linewidth=1, label=modelo, zorder=3)
    ax.set_yticks(pos, [nombres[clases[i]] for i in orden])
    ax.invert_yaxis()
    ax.set_xlim(max(0, min(v.min() for v in f1.values()) - 0.05), 1.02)
    ax.set_xlabel("F1 en el conjunto de prueba")
    ax.set_title(titulo)
    ax.legend(loc="upper left", title="Modelo", title_fontsize=9)
    _grilla(ax)
    _guardar(fig, ruta)


def ajuste_hiperparametros(busquedas, ruta, titulo_knn="k-NN: F1 según la cantidad de vecinos",
                           titulo_svm="SVM: F1 según C y gamma"):
    """Curvas de validación: F1 (CV) según el hiperparámetro principal."""
    fig, (izq, der) = plt.subplots(1, 2, figsize=(11, 4.2))

    # k-NN: F1 según la cantidad de vecinos k
    r = busquedas["k-NN"].cv_results_
    k = np.array(r["param_n_neighbors"], dtype=int)
    pesos = np.array(r["param_weights"])
    for peso, color, etiqueta in [("uniform", VERDE_AGUA, "voto igual"),
                                  ("distance", AZUL, "voto ponderado por distancia")]:
        m = pesos == peso
        orden = np.argsort(k[m])
        x, media, desvio = k[m][orden], r["mean_test_f1"][m][orden], r["std_test_f1"][m][orden]
        izq.plot(x, media, "o-", color=color, linewidth=2, label=etiqueta)
        izq.fill_between(x, media - desvio, media + desvio, color=color, alpha=0.12, linewidth=0)
    izq.set_xticks(sorted(set(k)))
    izq.set_xlabel("k (cantidad de vecinos)")
    izq.set_ylabel("F1 macro en validación cruzada")
    izq.set_title(titulo_knn)
    izq.legend(loc="lower left", fontsize=9)
    _grilla(izq, "y")

    # SVM: F1 según C, una curva por valor de gamma
    r = busquedas["SVM"].cv_results_
    C = np.array(r["param_C"], dtype=float)
    gamma = np.array(r["param_gamma"]).astype(str)
    for g, color in zip(["scale", "0.01", "0.1"], [AZUL, NARANJA, VERDE_AGUA]):
        m = gamma == g
        orden = np.argsort(C[m])
        der.plot(C[m][orden], r["mean_test_f1"][m][orden], "o-", color=color,
                 linewidth=2, label=f"gamma = {g}")
    mejor = busquedas["SVM"].best_params_
    der.scatter([mejor["C"]], [busquedas["SVM"].best_score_], s=180, facecolor="none",
                edgecolor=TINTA, linewidth=1.5, zorder=4, label="elegido")
    der.set_xscale("log")
    der.set_xticks([0.1, 1, 10, 100], ["0,1", "1", "10", "100"])
    der.set_xlabel("C (escala logarítmica)")
    der.set_ylabel("F1 macro en validación cruzada")
    der.set_title(titulo_svm)
    der.legend(loc="lower right", fontsize=9)
    _grilla(der, "y")
    _guardar(fig, ruta)


def matriz_confusion(y_prueba, pred, clases, nombres, ruta, cerrar=True,
                     titulo="Matriz de confusión del SVM en el conjunto de prueba"):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(
        y_prueba, pred, labels=clases, display_labels=[nombres[c] for c in clases],
        cmap="Blues", colorbar=False, xticks_rotation=20, ax=ax)
    ax.set_title(titulo)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    _guardar(fig, ruta, cerrar)


def _miniatura(img, mascara=None, lado=150):
    """Foto en RGB con el contorno de la hoja dibujado (si se pasa la máscara)."""
    vista = img.copy()
    if mascara is not None:
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vista, contornos, -1, (214, 120, 42), 2)    # azul en BGR
    return cv2.cvtColor(cv2.resize(vista, (lado, lado)), cv2.COLOR_BGR2RGB)


def ejemplos_por_clase(fotos, nombres, ruta, mascara_hoja):
    """Mosaico: algunas fotos de cada clase con el contorno de la hoja que analiza el
    sistema. fotos = {clase: [imagen, imagen, ...]}"""
    clases = list(fotos)
    n = max(len(v) for v in fotos.values())
    ancho, alto = 1.5 * n + 1.5, 1.55 * len(clases) + 0.5
    fig, ejes = plt.subplots(len(clases), n, figsize=(ancho, alto))
    for f, clase in enumerate(clases):
        for c in range(n):
            ax = ejes[f, c]
            ax.axis("off")
            if c < len(fotos[clase]):
                img = fotos[clase][c]
                ax.imshow(_miniatura(img, mascara_hoja(img)))
        ejes[f, 0].text(-0.08, 0.5, nombres[clase], transform=ejes[f, 0].transAxes,
                        ha="right", va="center", fontsize=10, fontweight="bold")
    fig.suptitle("Fotos del dataset de Rauf et al. (contorno azul: la hoja que mide el sistema)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=1.5 / ancho, right=0.99, top=1 - 0.5 / alto, bottom=0.01,
                        wspace=0.05, hspace=0.08)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def errores(imagenes, reales, predichas, nombres, ruta, maximo=10):
    """Fotos de prueba que el SVM clasificó mal: clase real y clase predicha."""
    malas = [i for i, (r, p) in enumerate(zip(reales, predichas)) if r != p][:maximo]
    if not malas:
        return
    columnas = min(5, len(malas))
    filas = int(np.ceil(len(malas) / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(2.3 * columnas, 3.0 * filas), squeeze=False)
    for ax in ejes.ravel():
        ax.axis("off")
    for ax, i in zip(ejes.ravel(), malas):
        ax.imshow(_miniatura(imagenes[i]))
        ax.set_title(f"real: {nombres[reales[i]]}\npredicha: {nombres[predichas[i]]}",
                     fontsize=8, fontweight="normal", loc="center", color=TINTA_SUAVE)
    fig.suptitle(f"Fotos de prueba que el SVM clasificó mal ({len(malas)} de {len(reales)})",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=1 - 0.55 / (3.0 * filas),
                        wspace=0.08, hspace=0.32)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
