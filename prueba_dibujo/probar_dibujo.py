"""Prueba el sistema con UN dibujo hecho en Paint.

Primero hay que correr  entrenar_dibujos.py  (una sola vez).

Uso:
    python probar_dibujo.py mi_dibujo.png
    python probar_dibujo.py              (usa mi_dibujo.png de esta carpeta)

Cómo dibujar para que el sistema lo entienda:
  - Fondo blanco y UNA hoja de soja verde (tres folíolos ovalados, o uno solo),
    pintada con el balde de pintura, que ocupe buena parte de la imagen.
  - Encima, los síntomas:
      roya                 muchos puntitos chicos marrón rojizo
      mancha ojo de rana   manchas redondas gris o castaño claro con borde marrón oscuro
      mildiu               zonas grandes amarillo pálido
      tizón por Cercospora zonas grandes violáceas o bronceadas
      sana                 nada, la hoja verde lisa
  - Guardar como PNG.
"""
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from caracteristicas import NOMBRES, extraer_caracteristicas, leer_imagen, mascara_objeto

MOSTRAR_VENTANA = True
CARPETA = Path(__file__).parent
NOMBRE_ES = {"sana": "sana", "roya": "roya asiática", "mancha_ojo_de_rana": "mancha ojo de rana",
             "mildiu": "mildiu", "tizon_por_cercospora": "tizón por Cercospora"}


def predecir(x, guardado):
    """Aplica un modelo guardado (escalador + SVM) a un vector de características."""
    x_esc = guardado["escalador"].transform([x])            # solo transform, nunca fit
    modelo = guardado["modelo"]
    puntajes = modelo.decision_function(x_esc)[0]
    return modelo.predict(x_esc)[0], puntajes


def mostrar(img, ruta, es_soja, enfermedad, ranking, x):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    a1.imshow(rgb); a1.set_title("Tu dibujo", fontsize=10); a1.axis("off")

    mascara = mascara_objeto(img) > 0
    vista = rgb.copy(); vista[~mascara] = 225
    a2.imshow(vista); a2.axis("off"); a2.set_title("Lo que el sistema analizó", fontsize=10)

    nombres = ["verde", "amarillo pálido", "marrón rojizo", "violeta", "gris claro", "oscuro"]
    cols = ["prop_verde", "prop_amarillo_palido", "prop_marron_rojizo", "prop_violeta",
            "prop_gris_claro", "prop_oscuro"]
    colores = ["#3a9a3a", "#e8d36a", "#8a3a1a", "#7a3a8a", "#b0b0b0", "#222222"]
    v = pd.Series(x, index=NOMBRES)[cols].values * 100
    barras = a3.barh(nombres[::-1], v[::-1], color=colores[::-1], height=0.6)
    a3.bar_label(barras, fmt="%.0f %%", padding=3, fontsize=8)
    a3.set_xlim(0, 100); a3.set_xlabel("% del objeto dibujado")
    a3.set_title(f"Colores medidos  ·  zonas no verdes: {int(pd.Series(x, index=NOMBRES)['n_manchas'])}",
                 fontsize=10)
    a3.spines[["top", "right"]].set_visible(False)

    if es_soja:
        titulo = f"Hoja de soja detectada  →  enfermedad: {NOMBRE_ES[enfermedad]}"
        detalle = "Ranking: " + "  >  ".join(NOMBRE_ES[c] for c in ranking.index[:3])
    else:
        titulo = "No se detectó una hoja de soja"
        detalle = "El dibujo no tiene la forma o el color de una hoja de soja."
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.885, detalle, fontsize=9, color="#52514e")
    fig.text(0.01, 0.01, f"Archivo: {ruta.name}  ·  Sistema de prueba entrenado con dibujos generados "
             "por código, no con fotos reales.", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(CARPETA / "resultados" / "resultado_dibujo.png", dpi=150)


if __name__ == "__main__":
    ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else CARPETA / "mi_dibujo.png"
    if not ruta.exists():
        sys.exit(f"No encuentro la imagen {ruta}. Dibujen una hoja en Paint y guárdenla con ese nombre.")
    modelos = joblib.load(CARPETA / "resultados" / "modelos_dibujos.joblib")

    img = leer_imagen(ruta)
    x = extraer_caracteristicas(img)

    planta, _ = predecir(x, modelos["planta"])
    es_soja = planta == "hoja_de_soja"
    enfermedad, ranking = None, pd.Series(dtype=float)
    print(f"\nImagen: {ruta}")
    if es_soja:
        enfermedad, puntajes = predecir(x, modelos["enfermedad"])
        ranking = pd.Series(puntajes, index=modelos["enfermedad"]["modelo"].classes_).sort_values(ascending=False)
        print("1) ¿Es una hoja de soja?  SÍ")
        print(f"2) Enfermedad: {NOMBRE_ES[enfermedad]}\n")
        print("Ranking del SVM (puntaje más alto = más parecido):")
        for i, (c, p) in enumerate(ranking.items(), start=1):
            print(f"   {i}. {NOMBRE_ES[c]:<22s} puntaje {p:5.2f}")
    else:
        print("1) ¿Es una hoja de soja?  NO -> no se analiza la enfermedad")

    mostrar(img, ruta, es_soja, enfermedad, ranking, x)
    print(f"\nGráfico guardado en {CARPETA / 'resultados' / 'resultado_dibujo.png'}")
    if MOSTRAR_VENTANA:
        plt.show()
