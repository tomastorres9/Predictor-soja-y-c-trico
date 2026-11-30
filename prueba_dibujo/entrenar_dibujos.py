"""Entrena el sistema de prueba con dibujos generados por generar_dibujos.py.

Dos clasificadores SVM, uno detrás del otro:
  Modelo 1 (planta):     ¿el dibujo es una hoja de soja u otra cosa?
  Modelo 2 (enfermedad): si es hoja de soja, ¿sana, roya, ojo de rana, mildiu o Cercospora?

Mismo esquema que el resto del TP: 80 % entrenamiento / 20 % prueba, StandardScaler
ajustado solo con el entrenamiento, validación cruzada de 5 folds para elegir C y gamma,
y evaluación única en la prueba.

Uso:  python entrenar_dibujos.py
"""
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from caracteristicas import LADO, extraer_caracteristicas, preparar
from generar_dibujos import generar

SEMILLA = 67
DIBUJOS_POR_CLASE = 300
CARPETA = Path(__file__).parent
RESULTADOS = CARPETA / "resultados"
RESULTADOS.mkdir(exist_ok=True)


def entrenar_svm(X, y, nombre):
    """Divide, estandariza, elige C y gamma con CV y evalúa en prueba. Devuelve el modelo."""
    X_ent, X_prueba, y_ent, y_prueba = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEMILLA)
    escalador = StandardScaler()
    X_ent_esc = escalador.fit_transform(X_ent)      # aprende media y desvío del entrenamiento
    X_prueba_esc = escalador.transform(X_prueba)    # la prueba solo se transforma

    busqueda = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=SEMILLA),
        {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1]},
        cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA), scoring="f1_macro", n_jobs=-1)
    busqueda.fit(X_ent_esc, y_ent)

    print(f"\n=== {nombre} ===")
    print(f"Entrenamiento: {len(y_ent)} dibujos  |  Prueba: {len(y_prueba)} dibujos")
    print(f"Mejores hiperparámetros: {busqueda.best_params_}  |  F1 macro (CV): {busqueda.best_score_:.3f}")
    print("Resultados en el conjunto de prueba:")
    print(classification_report(y_prueba, busqueda.predict(X_prueba_esc), zero_division=0))
    return {"escalador": escalador, "modelo": busqueda.best_estimator_}


if __name__ == "__main__":
    print(f"Generando {DIBUJOS_POR_CLASE} dibujos por clase...")
    imagenes, planta, enfermedad = generar(DIBUJOS_POR_CLASE, SEMILLA)
    imagenes = [preparar(img) for img in imagenes]
    print("Extrayendo características...")
    X = np.array([extraer_caracteristicas(img) for img in imagenes])
    planta, enfermedad = np.array(planta), np.array(enfermedad, dtype=object)

    modelo_planta = entrenar_svm(X, planta, "Modelo 1: ¿es una hoja de soja?")
    es_soja = planta == "hoja_de_soja"
    modelo_enfermedad = entrenar_svm(X[es_soja], enfermedad[es_soja].astype(str),
                                     "Modelo 2: ¿qué enfermedad tiene?")

    joblib.dump({"planta": modelo_planta, "enfermedad": modelo_enfermedad},
                RESULTADOS / "modelos_dibujos.joblib")

    # Mosaico con ejemplos de lo que vio el modelo (6 por clase)
    filas = []
    for clase in ["sana", "roya", "mancha_ojo_de_rana", "mildiu", "tizon_por_cercospora", None]:
        idx = [i for i, e in enumerate(enfermedad) if e == clase][:6]
        filas.append(np.hstack([cv2.resize(imagenes[i], (128, 128)) for i in idx]))
    cv2.imwrite(str(RESULTADOS / "ejemplos_de_entrenamiento.png"), np.vstack(filas))

    print(f"Modelos guardados en {RESULTADOS / 'modelos_dibujos.joblib'}")
    print(f"Ejemplos de dibujos de entrenamiento en {RESULTADOS / 'ejemplos_de_entrenamiento.png'}")
    print("(filas: sana, roya, ojo de rana, mildiu, Cercospora, otra cosa)")
