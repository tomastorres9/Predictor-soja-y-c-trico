# Prototipo: clasificador de enfermedades de soja (datos tabulares)

Primer prototipo de la propuesta. Implementa la parte de Inteligencia Computacional
(SVM vs. Random Forest vs. k-NN, validación cruzada k-fold, métricas y matriz de
confusión) con **Soybean (Large) de UCI**, la referencia 8 de la propuesta, que ya
viene en forma de datos y no de imágenes.

Cada fila describe una planta con 35 atributos categóricos (manchas en hojas,
estado del tallo, vainas, semillas, raíz y clima). Más adelante esos atributos se
reemplazan por las características de color y textura extraídas de las fotos; el
resto del código (entrenamiento, validación, métricas y predicción) no cambia.

## Cómo correrlo

```bash
pip install -r requirements.txt
python entrenar.py     # entrena, compara los 3 modelos y guarda el SVM (~20 s)
python predecir.py     # clasifica un caso de prueba con el modelo guardado
```

## Archivos

| Archivo | Qué hace |
| --- | --- |
| `datos.py` | Lee los archivos de UCI, traduce los códigos a etiquetas legibles y quita repetidos |
| `entrenar.py` | Validación cruzada de 5 folds sobre el entrenamiento para elegir hiperparámetros; compara SVM, Random Forest y k-NN; evalúa en prueba; guarda el SVM |
| `graficos.py` | Los gráficos de resultados; los llama `entrenar.py` |
| `predecir.py` | Clasifica una planta descrita en el diccionario `CASO` |
| `datos/soybean-large.data` | Entrenamiento oficial de UCI (307 plantas) |
| `datos/soybean-large.test` | Prueba oficial de UCI (376 plantas) |
| `datos/soybean-large.names` | Documentación oficial: atributos, valores y clases |
| `resultados/` | Se genera al correr `entrenar.py`: tabla comparativa, reporte por clase, 5 gráficos y modelo |

## Gráficos que genera `entrenar.py`

| Archivo | Qué muestra |
| --- | --- |
| `1_distribucion_clases.png` | Plantas por enfermedad en entrenamiento y prueba (desbalance) |
| `2_comparacion_modelos.png` | F1 macro de cada modelo: validación cruzada (media ± desvío) vs. prueba |
| `3_f1_por_enfermedad.png` | F1 de cada enfermedad en prueba, para los tres modelos |
| `4_ajuste_hiperparametros.png` | Cómo cambia el F1 según k (k-NN) y según C y gamma (SVM) |
| `5_matriz_confusion_svm.png` | Aciertos y confusiones del SVM en prueba |

`predecir.py` además guarda `prediccion_caso.png`: compara los síntomas de la planta
clasificada con las dos enfermedades mejor puntuadas. Para cada síntoma muestra qué
porcentaje de las plantas de entrenamiento de cada enfermedad lo tiene. Es una
comparación descriptiva con los datos, no el cálculo interno del SVM.

**Ventanas:** al terminar, `entrenar.py` abre la matriz de confusión y `predecir.py` abre
el gráfico de síntomas. Hay que cerrar la ventana para que el programa termine. Para no
abrirlas, pongan `MOSTRAR_VENTANA = False` al principio de cada script. Los gráficos se
sobrescriben en cada ejecución.

## Decisiones tomadas

- **División oficial:** se respeta la separación entrenamiento/prueba que trae UCI.
  La prueba no se usa para elegir hiperparámetros: se evalúa una sola vez al final.
- **15 clases:** la documentación de UCI indica que solo las primeras 15 clases se
  usaron en trabajos previos; las otras 4 tienen muy pocos ejemplos (una de ellas,
  1 solo en entrenamiento), lo que impide validar con 5 folds. Quedan 290 plantas
  de entrenamiento y 340 de prueba, las mismas cifras que cita `soybean-large.names`.
- **Repetidos:** se quitan las plantas repetidas dentro de cada archivo y las 27 de
  prueba idénticas a una de entrenamiento, para no evaluar con casos ya vistos.
  Quedan 287 de entrenamiento y 296 de prueba.
- **Codificación:** los atributos son categorías, así que se pasan a columnas 0/1
  (`OneHotEncoder`). Un valor desconocido ("?") se trata como una categoría más.
- **Desbalance:** `class_weight="balanced"` en SVM y Random Forest, y F1 macro como
  métrica para elegir modelo.
- **Puntaje, no probabilidad:** `predecir.py` ordena las clases con el puntaje de
  decisión del SVM, que no es una probabilidad calibrada.

## Fuente de los datos

Michalski, R. y Chilausky, R. (1980). *Soybean (Large)* [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5JG6Z (CC BY 4.0). Archivos descargados de
https://archive.ics.uci.edu/dataset/90/soybean+large
