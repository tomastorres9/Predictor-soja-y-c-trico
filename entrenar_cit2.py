"""Entrena y compara SVM, Random Forest y k-NN con fotos de hojas de cítricos.

Mismo esquema que la parte de soja, pero los datos de entrada son FOTOS:
  1. Se limpian las fotos repetidas y cada foto se convierte en 53 números de
     color, textura y manchas (datos.py y caracteristicas.py).
  2. División 80 % entrenamiento / 20 % prueba, estratificada. La prueba NO se
     toca hasta el final.
  3. StandardScaler: se ajusta con el entrenamiento y la prueba solo se transforma.
  4. Con el entrenamiento, validación cruzada k-fold (k = 5) en clasificadores directos.
  5. Comparar los tres modelos con exactitud, sensibilidad y F1.
  6. Evaluar una sola vez en el conjunto de prueba.
  7. Entrenar un segundo SVM, solo con color y manchas, para probar con dibujos.
  8. Generar los gráficos (graficos.py) y guardar los modelos para probar_citrico.py.

Uso:  python descargar_datos.py     (una sola vez, baja las fotos)
      python entrenar_citricos.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import graficos
from caracteristicas import COLUMNAS_DIBUJO, leer_imagen, mascara_hoja
from datos import CLASES, DATOS, NOMBRE_ES, cargar_datos

SEMILLA = 67  # fija el azar para que los resultados se puedan repetir
MOSTRAR_VENTANA = True  # al final abre la matriz de confusión; False para no abrirla
RESULTADOS = Path(__file__).parent / "resultados"
RESULTADOS.mkdir(exist_ok=True)


print("Cargando las fotos y extrayendo características...")
(X_ent, y_ent), (X_prueba, y_prueba), archivos_prueba = cargar_datos(SEMILLA)
#guarda el 80% de los datos para entrenar y 20%para prueba
print(f"Características por foto: {X_ent.shape[1]}  |  Clases: {y_ent.nunique()}  |  "
      f"Entrenamiento: {len(y_ent)} fotos  |  Prueba: {len(y_prueba)} fotos\n")

# ------------------------------------------------------------- preprocesamiento
# StandardScaler lleva cada característica a media 0 y desvío 1, porque están en
# escalas muy distintas (un histograma va de 0 a 1; el contraste GLCM, de 0 a cientos)
# y el SVM y el k-NN miden distancias: sin escalar, mandarían las más grandes.
# Se ajusta (fit) SOLO con el entrenamiento; la prueba solo se transforma.

# 1. Instanciamos el escalador
escalador = StandardScaler()

# 2. Ajustamos y transformamos los datos de entrenamiento
X_ent_esc = escalador.fit_transform(X_ent)

# 3. Transformamos (SOLO transform) los datos de prueba
X_prueba_esc = escalador.transform(X_prueba)


# ------------------------------------------------------------- modelos
# Definición directa de modelos (sin grilla de búsqueda)
modelos = {
    "SVM": SVC(C=10, gamma=0.01, kernel="rbf", class_weight="balanced", random_state=SEMILLA),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=SEMILLA),
    "k-NN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
}

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

# --------------------------------------------- validación cruzada (k = 5)
filas = []
cv_resultados = {}  # Diccionario para guardar datos para el gráfico comparativo
print("=== VALIDACIÓN CRUZADA EN ENTRENAMIENTO (5-fold) ===")
for nombre, modelo in modelos.items():
    # Evaluamos el modelo en los 5 folds con la métrica F1 macro
    scores = cross_val_score(modelo, X_ent_esc, y_ent, cv=folds, scoring="f1_macro", n_jobs=-1)
    
    media = scores.mean()
    desvio = scores.std()
    
    # Guardamos los números puros para el gráfico
    cv_resultados[nombre] = {"media": media, "desvio": desvio}
    
    print(f"{nombre} -> F1 (CV): {media:.3f} ± {desvio:.3f}")
    
    filas.append({
        "modelo": nombre,
        "f1 (CV)": f"{media:.3f} ± {desvio:.3f}"
    })

print("/n")
# ------------------------------------- evaluación final en el conjunto de prueba
predicciones = {}
print("=== EVALUACIÓN EN CONJUNTO DE PRUEBA ===")
for i, (nombre, modelo) in enumerate(modelos.items()):
    # Entrenamos explícitamente sobre todo el conjunto de entrenamiento escalado
    modelo.fit(X_ent_esc, y_ent)
    
    # Predecimos sobre el conjunto de prueba
    preds = modelo.predict(X_prueba_esc)
    predicciones[nombre] = preds
    
    # Calculamos métricas explícitas
    acc = accuracy_score(y_prueba, preds)
    rec = recall_score(y_prueba, preds, average="macro", zero_division=0)
    f1 = f1_score(y_prueba, preds, average="macro", zero_division=0)
    
    # Guardamos en la tabla
    filas[i]["exactitud (prueba)"] = round(acc, 3)
    filas[i]["sensibilidad (prueba)"] = round(rec, 3)
    filas[i]["f1 (prueba)"] = round(f1, 3)
    
    print(f"{nombre} -> Exactitud: {acc:.3f} | Sensibilidad: {rec:.3f} | F1: {f1:.3f}")

comparacion = pd.DataFrame(filas)
comparacion.to_csv(RESULTADOS / "comparacion_modelos.csv", index=False)
print("\nTabla comparativa guardada:")
print(comparacion[["modelo", "f1 (CV)", "exactitud (prueba)", "sensibilidad (prueba)", "f1 (prueba)"]].to_string(index=False), "\n")

# Reporte detallado para la SVM (el modelo seleccionado)
svm = modelos["SVM"]
preds_svm = predicciones["SVM"]
clases_unicas = sorted(y_prueba.unique())

print("SVM - métricas por enfermedad:")
print(f"{'Enfermedad (Clase)':<35} | {'Precisión':<10} | {'Sensibilidad':<12} | {'F1-score':<8}")
print("-" * 75)
#vemos las metricas del SVM para cada clase, es decir cada enfermedad
for clase in clases_unicas:
    prec_clase = precision_score(y_prueba, preds_svm, labels=[clase], average="macro", zero_division=0)
    rec_clase = recall_score(y_prueba, preds_svm, labels=[clase], average="macro", zero_division=0)
    f1_clase = f1_score(y_prueba, preds_svm, labels=[clase], average="macro", zero_division=0)
    
    nombre_esp = NOMBRE_ES.get(clase, clase)
    print(f"{nombre_esp:<35} | {prec_clase:<10.3f} | {rec_clase:<12.3f} | {f1_clase:<8.3f}")

print("\n")


# ------------------------------------------ segundo SVM, para probar con dibujos
# Mismas fotos, misma división y mismo procedimiento, pero solo con las 15
# características de color y manchas (COLUMNAS_DIBUJO). Lo usa probar_citrico.py
# cuando la imagen es un dibujo de Paint. Sigue aprendiendo de FOTOS REALES.
escalador_dib = StandardScaler()
X_ent_dib = escalador_dib.fit_transform(X_ent[COLUMNAS_DIBUJO])
X_prueba_dib = escalador_dib.transform(X_prueba[COLUMNAS_DIBUJO])

svm_dib = SVC(C=1, gamma="scale", kernel="rbf", class_weight="balanced", random_state=SEMILLA)

# Validación cruzada para el modelo de dibujos
scores_dib = cross_val_score(svm_dib, X_ent_dib, y_ent, cv=folds, scoring="f1_macro", n_jobs=-1)
f1_cv_dib = scores_dib.mean()

# Entrenamiento final y predicción en prueba
svm_dib.fit(X_ent_dib, y_ent)
preds_dib = svm_dib.predict(X_prueba_dib)
f1_dib = f1_score(y_prueba, preds_dib, average="macro", zero_division=0)

print(f"SVM para dibujos (solo color y manchas, {len(COLUMNAS_DIBUJO)} características): ")
print(f"F1 (CV) {f1_cv_dib:.3f}  |  F1 (prueba) {f1_dib:.3f}\n")


# --------------------------------------------------------------- gráficos
fotos_prueba = [leer_imagen(DATOS / a) for a in archivos_prueba]
ejemplos = {c: [f for f, y in zip(fotos_prueba, y_prueba) if y == c][:7] for c in CLASES}

graficos.distribucion_clases(y_ent, y_prueba, NOMBRE_ES, RESULTADOS / "1_distribucion_clases.png")
graficos.comparacion_modelos(cv_resultados, y_prueba, predicciones, RESULTADOS / "2_comparacion_modelos.png")
graficos.f1_por_clase(y_prueba, predicciones, NOMBRE_ES, RESULTADOS / "3_f1_por_clase.png")
# Se eliminó la llamada a graficos.ajuste_hiperparametros() porque ya no hay GridSearchCV
graficos.ejemplos_por_clase(ejemplos, NOMBRE_ES, RESULTADOS / "6_ejemplos_de_fotos.png", mascara_hoja)
graficos.errores(fotos_prueba, list(y_prueba), list(predicciones["SVM"]), NOMBRE_ES,
                 RESULTADOS / "7_errores_svm.png")
graficos.matriz_confusion(y_prueba, predicciones["SVM"], CLASES, NOMBRE_ES,
                          RESULTADOS / "5_matriz_confusion_svm.png", cerrar=False)


# -------------------------------------------------------- guardar el modelo
# Guardamos un diccionario con el escalador y el modelo para procesar fotos nuevas
joblib.dump({"escalador": escalador, "modelo": svm}, RESULTADOS / "modelo_svm.joblib")
joblib.dump({"escalador": escalador_dib, "modelo": svm_dib},
            RESULTADOS / "modelo_svm_dibujos.joblib")
print(f"Modelos, tabla comparativa y gráficos guardados en: {RESULTADOS}")

if MOSTRAR_VENTANA:
    print("Abriendo la matriz de confusión (cierren la ventana para terminar)...")
    graficos.plt.show()