"""Usa el modelo entrenado para clasificar una planta nueva.

Primero hay que correr  entrenar.py  (genera resultados/modelo_svm.joblib).
Uso:  python predecir.py

El caso de prueba es una planta REAL de soybean-large.test (el conjunto
de prueba oficial de UCI, que el modelo nunca vio al entrenar). Según el
dataset, su enfermedad es "frog-eye-leaf-spot" (mancha ojo de rana). Para probar otro caso, cambien
los valores del diccionario CASO: los valores válidos de cada atributo
están en datos.py (CODIGOS). Si no conocen un atributo, pongan "?".
"""
from pathlib import Path

import joblib
import pandas as pd

import graficos
from datos import ATRIBUTOS, NOMBRE_ES, VALORES_VALIDOS, cargar_datos, describir

MOSTRAR_VENTANA = True  # abre el gráfico de puntajes; False para no abrirlo
CARPETA = Path(__file__).parent / "resultados"
CASO = {
    # Condiciones del lote (clima cálido y seco en agosto)
    "date": "august",
    "plant-stand": "normal",
    "precip": "lt-norm",             # lluvias por debajo de lo normal
    "temp": "gt-norm",              # temperatura por encima de lo normal
    "hail": "no",
    "crop-hist": "same-lst-yr",
    "area-damaged": "whole-field",   # afectó a todo el lote
    "severity": "minor",
    "seed-tmt": "none",
    "germination": "90-100%",
    "plant-growth": "norm",
    
    # Hojas (síntoma clave: moho visible en la cara superior)
    "leaves": "abnorm",
    "leafspots-halo": "absent",
    "leafspots-marg": "dna",
    "leafspot-size": "dna",
    "leaf-shread": "absent",
    "leaf-malf": "absent",
    "leaf-mild": "upper-surf",       # <-- Moho en la superficie superior

    # Tallo (completamente sano)
    "stem": "norm",
    "lodging": "no",
    "stem-cankers": "absent",
    "canker-lesion": "dna",
    "fruiting-bodies": "absent",
    "external-decay": "absent",
    "mycelium": "absent",
    "int-discolor": "none",
    "sclerotia": "absent",

    # Vainas, semillas y raíz (sin síntomas)
    "fruit-pods": "norm",
    "fruit-spots": "absent",
    "seed": "norm",
    "mold-growth": "absent",
    "seed-discolor": "absent",
    "seed-size": "norm",
    "shriveling": "absent",
    "roots": "norm",
}
"""
CASO = {
    # condiciones del lote y de la campaña
    "date": "august",               # mes de la observación
    "plant-stand": "lt-normal",     # densidad de plantas menor a la normal
    "precip": "gt-norm",            # lluvias por encima de lo normal
    "temp": "norm",                 # temperatura normal
    "hail": "yes",                  # hubo granizo
    "crop-hist": "same-lst-sev-yrs",  # soja en el mismo lote varios años
    "area-damaged": "scattered",    # daño disperso en el lote
    "severity": "pot-severe",       # potencialmente severo
    "seed-tmt": "none",             # semilla sin tratar
    "germination": "lt-80%",       # germinación menor al 80 %
    "plant-growth": "norm",
    # hojas
    "leaves": "abnorm",             # hojas con síntomas
    "leafspots-halo": "no-yellow-halos",  # manchas SIN halo amarillo
    "leafspots-marg": "w-s-marg",   # manchas con margen acuoso
    "leafspot-size": "gt-1/8",      # manchas de más de 1/8 de pulgada (~3 mm)
    "leaf-shread": "absent",
    "leaf-malf": "absent",
    "leaf-mild": "absent",          # sin moho visible
    # tallo
    "stem": "abnorm",
    "lodging": "yes",               # plantas volcadas
    "stem-cankers": "above-sec-nde",
    "canker-lesion": "dk-brown-blk",  # lesión marrón oscura a negra
    "fruiting-bodies": "absent",
    "external-decay": "firm-and-dry",
    "mycelium": "absent",
    "int-discolor": "none",
    "sclerotia": "absent",
    # vainas, semillas y raíz
    "fruit-pods": "diseased",
    "fruit-spots": "colored",
    "seed": "norm",
    "mold-growth": "absent",
    "seed-discolor": "absent",
    "seed-size": "norm",
    "shriveling": "absent",
    "roots": "norm",
}
"""

def validar(caso):
    """Completa con "?" lo que falte y avisa si hay valores mal escritos."""
    fila = {}
    for atributo in ATRIBUTOS:
        valor = caso.get(atributo, "?")
        if valor not in VALORES_VALIDOS[atributo]:
            raise ValueError(f'"{valor}" no es válido para "{atributo}". '
                             f"Opciones: {VALORES_VALIDOS[atributo]}")
        fila[atributo] = valor
    return pd.DataFrame([fila])


def puntajes(caso, encoder, modelo):
    """Puntaje del SVM para cada una de las 15 clases, de mayor a menor.

    Primero codifica la planta con el MISMO OneHotEncoder del entrenamiento
    (solo transform, nunca fit). El SVM multiclase compara las enfermedades
    de a pares (uno contra uno): redondeado, el puntaje es la cantidad de
    duelos que ganó cada clase.
    """
    X = encoder.transform(validar(caso))
    valores = modelo.decision_function(X)[0]        # un puntaje por clase
    return pd.Series(valores, index=modelo.classes_).sort_values(ascending=False)


def clasificar(caso, encoder, modelo, n=3):
    """Devuelve las n clases mejor puntuadas por el SVM, de mayor a menor."""
    return list(puntajes(caso, encoder, modelo).head(n).items())


if __name__ == "__main__":
    # entrenar.py guarda un diccionario con el codificador y el SVM
    guardado = joblib.load(CARPETA / "modelo_svm.joblib")
    encoder, modelo = guardado["encoder"], guardado["modelo"]
    ranking = clasificar(CASO, encoder, modelo)

    clase, _ = ranking[0]
    print(f"\nCultivo: soja\nClase predicha: {NOMBRE_ES[clase]}  ({clase})\n")
    print("Clases mejor puntuadas por el SVM (duelos ganados de 14, uno contra uno):")
    for posicion, (c, p) in enumerate(ranking, start=1):
        print(f"  {posicion}. {NOMBRE_ES[c]:<45s} {round(p):2d} duelos  (puntaje {p:6.2f})")
    print("\nAviso: resultado experimental. El puntaje ordena las clases; no es una "
          "probabilidad agronómica.\nEl modelo solo conoce las enfermedades del dataset. "
          "Para un diagnóstico, consulte a un profesional.")

    # Gráfico: síntomas de esta planta frente a las dos enfermedades finalistas
    (X_ent, y_ent), _ = cargar_datos()
    segunda, _ = ranking[1]
    graficos.comparacion_sintomas(validar(CASO).iloc[0].to_dict(), X_ent, y_ent, clase, segunda,
                                  NOMBRE_ES, describir, CARPETA / "prediccion_caso.png")
    print(f"\nGráfico guardado en: {CARPETA / 'prediccion_caso.png'}")
    if MOSTRAR_VENTANA:
        graficos.plt.show()
