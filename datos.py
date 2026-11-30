"""Carga las fotos de hojas de cítricos, las limpia y las convierte en una tabla de
características.

LIMPIEZA (importante, lo encontramos revisando el dataset):
  - Muchas hojas están fotografiadas DOS o más veces (la misma hoja, apenas corrida).
    Si una copia queda en entrenamiento y otra en prueba, el modelo "ya vio" la foto
    de prueba y el resultado sale mejor de lo que es. Por eso se deja UNA foto por hoja.
  - Algunas hojas aparecen en DOS carpetas distintas (por ejemplo, la misma foto en
    "mancha negra" y en "HLB"). No podemos saber cuál etiqueta es la correcta, así que
    esas fotos se descartan.
  Para encontrar fotos de la misma hoja se recorta la hoja, se achica a 24 x 24 píxeles
  y se comparan esas miniaturas: dos fotos de la misma hoja dan casi la misma miniatura.

Cada foto pasa por caracteristicas.py y queda como una fila de números. Como esto tarda
un poco, la tabla limpia se guarda en  resultados/caracteristicas.csv  y las veces
siguientes se lee directo de ahí. Si cambian caracteristicas.py, borren ese archivo.
La lista de fotos descartadas queda en  resultados/fotos_descartadas.csv .
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split

from caracteristicas import NOMBRES, extraer_caracteristicas, leer_imagen, mascara_hoja

CARPETA = Path(__file__).parent
DATOS = CARPETA / "datos"
CACHE = CARPETA / "resultados" / "caracteristicas.csv"
DESCARTADAS = CARPETA / "resultados" / "fotos_descartadas.csv"

CLASES = ["sana", "mancha_negra", "cancrosis", "hlb"]
NOMBRE_ES = {"sana": "sana", "mancha_negra": "mancha negra",
             "cancrosis": "cancrosis", "hlb": "HLB (greening)"}
UMBRAL_MISMA_HOJA = 5   # diferencia promedio entre miniaturas por debajo de la cual es la misma hoja


def miniatura(img, mascara):
    """Recorte de la hoja achicado a 24 x 24 (en color Lab) + su ancho y alto."""
    x, y, ancho, alto = cv2.boundingRect(mascara)
    recorte = cv2.cvtColor(img[y:y + alto, x:x + ancho], cv2.COLOR_BGR2LAB)
    chica = cv2.resize(recorte, (24, 24), interpolation=cv2.INTER_AREA)
    return np.concatenate([chica.astype(np.float32).ravel(), [ancho / 4, alto / 4]])


def limpiar(tabla, miniaturas):
    """Deja una foto por hoja y descarta las hojas que aparecen con dos etiquetas."""
    m = np.array(miniaturas)
    # distancia entre cada par de fotos (promedio de las diferencias entre miniaturas)
    distancia = np.array([np.abs(m - fila).mean(axis=1) for fila in m])
    misma_hoja = distancia < UMBRAL_MISMA_HOJA
    # connected_components arma los grupos: si A se parece a B y B a C, A, B y C son la misma hoja
    _, grupo = connected_components(misma_hoja, directed=False)
    tabla = tabla.assign(hoja=grupo)

    clases_por_hoja = tabla.groupby("hoja")["clase"].nunique()
    contradictorias = clases_por_hoja.index[clases_por_hoja > 1]
    es_contradictoria = tabla["hoja"].isin(contradictorias)
    es_repetida = tabla.duplicated(subset="hoja") & ~es_contradictoria   # se queda la primera foto

    motivo = np.where(es_contradictoria, "misma hoja con dos etiquetas distintas",
                      "otra foto de la misma hoja")
    descartadas = tabla.loc[es_contradictoria | es_repetida, ["archivo", "clase", "hoja"]]
    descartadas = descartadas.assign(motivo=motivo[es_contradictoria | es_repetida])
    descartadas.to_csv(DESCARTADAS, index=False)

    print(f"  limpieza: {es_repetida.sum()} fotos repetidas de la misma hoja y "
          f"{es_contradictoria.sum()} fotos de hojas con dos etiquetas -> se descartan "
          f"(lista en {DESCARTADAS.name})")
    return tabla.loc[~(es_contradictoria | es_repetida)].drop(columns="hoja").reset_index(drop=True)


def tabla_de_caracteristicas():
    """Una fila por hoja: las características, la clase y el nombre del archivo."""
    if CACHE.exists():
        return pd.read_csv(CACHE)
    if not all((DATOS / c).exists() for c in CLASES):
        raise SystemExit("Faltan las fotos. Corran primero:  python descargar_datos.py")
    filas, miniaturas = [], []
    for clase in CLASES:
        fotos = sorted(p for p in (DATOS / clase).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        print(f"  extrayendo características de {len(fotos):3d} fotos de {NOMBRE_ES[clase]}...")
        for foto in fotos:
            img = leer_imagen(foto)
            mascara = mascara_hoja(img)
            fila = dict(zip(NOMBRES, extraer_caracteristicas(img, mascara)))
            fila["clase"], fila["archivo"] = clase, f"{clase}/{foto.name}"
            filas.append(fila)
            miniaturas.append(miniatura(img, mascara))
    CACHE.parent.mkdir(exist_ok=True)
    tabla = limpiar(pd.DataFrame(filas), miniaturas)
    tabla.to_csv(CACHE, index=False)
    return tabla


def cargar_datos(semilla):
    """Divide en 80 % entrenamiento y 20 % prueba, manteniendo la proporción de
    cada clase (stratify). El dataset no trae una división oficial.

    Devuelve ((X_ent, y_ent), (X_prueba, y_prueba), archivos_prueba)."""
    tabla = tabla_de_caracteristicas()
    X, y = tabla[NOMBRES], tabla["clase"]
    X_ent, X_prueba, y_ent, y_prueba, _, archivos_prueba = train_test_split(
        X, y, tabla["archivo"], test_size=0.20, stratify=y, random_state=semilla)
    return (X_ent, y_ent), (X_prueba, y_prueba), archivos_prueba
