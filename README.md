# Clasificador de enfermedades de hojas de cítricos

Parte de cítricos del TP: clasifica **fotos de hojas** de cítricos en 4 clases, con
aprendizaje automático clásico (sin redes neuronales), igual que la parte de soja.

| Clase | Enfermedad | Fotos originales |
| --- | --- | --- |
| `sana` | hoja sana | 58 |
| `mancha_negra` | mancha negra (*Phyllosticta citricarpa*) | 171 |
| `cancrosis` | cancrosis (*Xanthomonas citri*) | 163 |
| `hlb` | HLB o *greening* (*Candidatus Liberibacter*) | 204 |

```
foto ──► separar hoja y fondo ──► 53 números (color, textura, manchas) ──► SVM ──► enfermedad
```

## Cómo usarlo

```bash
pip install -r requirements.txt
python descargar_datos.py         # una sola vez: baja el ZIP de 67 MB y ordena las fotos
python entrenar_citricos.py       # ~1 min: entrena, compara los 3 modelos y hace los gráficos
python probar_citrico.py ejemplos/foto_cancrosis.png     # prueba una foto
python probar_citrico.py ejemplos/dibujo_cancrosis.png   # prueba un dibujo
```

`probar_citrico.py` sin argumentos busca `mi_hoja.png` en esta carpeta.

## Datos

Rauf, H. T. et al. (2019). *A citrus fruits and leaves dataset for detection and classification
of citrus diseases through machine learning*. Data in Brief, 26, 104340 — referencia [7] del TP.
Mendeley Data, doi:10.17632/3f83gxmv57.2, licencia CC BY 4.0.

- Usamos solo las **hojas**. La clase melanosis queda afuera: tiene 13 fotos, sacadas en el campo
  con otro fondo.
- **Limpieza** (`datos.py`). Revisando las fotos encontramos dos problemas del dataset:
  1. **90 fotos son otra toma de una hoja que ya está** (la misma hoja, apenas corrida). Si una
     copia cae en entrenamiento y otra en prueba, el modelo "ya vio" la foto de prueba. Dejamos una
     foto por hoja.
  2. **7 hojas (18 fotos) están en dos carpetas a la vez**, todas en "mancha negra" y "HLB".
     No sabemos cuál etiqueta es la correcta, así que las descartamos.

  Quedan **488 hojas distintas**: 390 para entrenar y 98 para la prueba (80 % / 20 %, estratificado,
  semilla 67). La lista de descartadas queda en `resultados/fotos_descartadas.csv`.

## Archivos

| Archivo | Qué hace |
| --- | --- |
| `descargar_datos.py` | Baja el ZIP de Mendeley y copia las hojas de las 4 clases a `datos/<clase>/` |
| `caracteristicas.py` | Lee una imagen, separa la hoja del fondo, corrige el color y la convierte en 53 números |
| `datos.py` | Arma la tabla de características de todas las fotos, la limpia y la divide en entrenamiento y prueba |
| `entrenar_citricos.py` | StandardScaler, validación cruzada de 5 folds para SVM, Random Forest y k-NN, evaluación en prueba, gráficos y modelos guardados |
| `graficos.py` | Los 7 gráficos de resultados |
| `probar_citrico.py` | Clasifica una foto o un dibujo y muestra el resultado en una ventana |
| `ejemplos/` | 4 fotos del conjunto de prueba (el modelo nunca las vio) y 4 dibujos |

### Las 53 características (`caracteristicas.py`)

Antes de medir, la hoja se separa del fondo (el fondo es gris, blanco o lila: casi sin color) y se
corrige el color usando el fondo como referencia de blanco. Todo se mide **solo dentro de la hoja**.

| Grupo | Cuántas | Qué mide |
| --- | --- | --- |
| Histogramas HSV | 24 | Cuánta hoja hay en cada rango de tono, saturación y brillo |
| Estadísticos Lab | 6 | Promedio y desvío de luminosidad (L), verde-rojo (a) y azul-amarillo (b) |
| Proporciones de color | 5 | Qué parte de la hoja es verde oscuro, verde claro, amarillo, marrón o muy oscuro |
| Textura GLCM | 4 | Contraste, homogeneidad, energía y correlación de los grises |
| Textura LBP | 10 | Histograma de patrones binarios locales (bordes, puntos, zonas lisas) |
| Manchas | 4 | Cantidad de manchas oscuras, su tamaño medio, qué parte de la hoja ocupan y cuánto amarillo las rodea (halo) |

## Resultados

Validación cruzada de 5 folds sobre el entrenamiento y evaluación única en la prueba (F1 macro):

| Modelo | F1 (CV) | F1 (prueba) | Exactitud (prueba) | Hiperparámetros elegidos |
| --- | --- | --- | --- | --- |
| **SVM** | 0.916 ± 0.011 | 0.897 | 0.898 | C = 10, gamma = 0.01 |
| Random Forest | 0.916 ± 0.017 | 0.923 | 0.918 | 100 árboles, sin límite de profundidad |
| k-NN | 0.866 ± 0.039 | 0.836 | 0.837 | k = 7, voto ponderado por distancia |

- SVM y Random Forest empatan en la validación cruzada; k-NN queda atrás.
- Por clase (SVM en prueba): cancrosis F1 0.97, sana 0.91, HLB 0.87, mancha negra 0.84.
- El error más común es **mancha negra ↔ HLB**: las dos ponen la hoja amarillenta. Es el mismo par
  que aparece mezclado en las carpetas del dataset.

Gráficos en `resultados/`: `1_distribucion_clases`, `2_comparacion_modelos`, `3_f1_por_clase`,
`4_ajuste_hiperparametros`, `5_matriz_confusion_svm` (se abre en una ventana al final),
`6_ejemplos_de_fotos` (con el contorno de la hoja que mide el sistema) y `7_errores_svm` (las fotos
de prueba que el SVM clasificó mal).

### Controles que hicimos

- **¿El modelo mira la hoja o el fondo?** Con el dataset original, un clasificador que ve *solo el
  fondo* acierta F1 0.89: cada clase se fotografió con otra luz o sobre otro papel. Por eso medimos
  solo dentro de la hoja y corregimos el color con el fondo. Con la corrección el F1 del SVM no
  cambia (0.926 → 0.924), lo que indica que no dependía del tinte de la luz.
- **Fotos repetidas**: antes de la limpieza el SVM daba F1 0.924 en CV; después, 0.916. La
  diferencia es chica, pero el número nuevo es el honesto.

## Probar con un dibujo de Paint

Un dibujo no se parece a una foto: tiene colores planos, sin la textura de una foto. Con las 53
características, el SVM de fotos dice "HLB" para cualquier dibujo. Por eso `entrenar_citricos.py`
entrena un **segundo SVM con las mismas fotos reales**, pero solo con las 15 características de
color y manchas (`COLUMNAS_DIBUJO`): F1 0.914 en CV y 0.901 en prueba, casi igual que el completo.
`probar_citrico.py` se da cuenta solo si la imagen es un dibujo (casi todos los píxeles iguales a
su vecino) y usa ese modelo.

### Cómo dibujar

- Fondo blanco, **una** hoja ovalada con contorno negro fino, que ocupe buena parte del lienzo.
- Usar **estos colores** (en Paint: *Editar colores* → escribir Rojo, Verde y Azul). Salen de las
  fotos reales del dataset: las hojas de las fotos son mucho más apagadas que el verde de Paint.

| Clase | Relleno de la hoja (R, G, B) | Síntomas encima |
| --- | --- | --- |
| sana | verde grisáceo **81, 83, 49** | nada |
| cancrosis | verde oliva **89, 94, 20** | **unas 20 manchitas** marrones **119, 85, 29**, cada una rodeada de un anillo amarillo **138, 128, 26** |
| mancha negra | oliva claro **102, 93, 31** | **2 manchas grandes** marrón oscuro **80, 58, 31** (cada una de 1/3 del ancho de la hoja) y 2 o 3 zonas amarillas **138, 128, 26** |
| HLB | mostaza apagado **88, 80, 24** | 4 a 6 zonas irregulares de **112, 101, 35** (moteado) |

- Guardar como **PNG** (en JPG los colores dejan de ser planos y el sistema lo toma como foto).

### Qué tan bien funciona con dibujos

Probamos 40 dibujos hechos por código imitando trazos a mano (contorno irregular, manchas
deformes, lienzos de distintos tamaños) con la tabla de arriba: acertó **10 de 10** en sana, HLB y
mancha negra, y **20 de 20** en cancrosis. Con menos manchitas (11 a 13 en vez de ~20) la cancrosis
se confunde con HLB en la mitad de los casos. Esos dibujos los hizo Claude; la prueba de verdad es
con dibujos de ustedes.

## Limitaciones (importante para la presentación)

- Las fotos son de **hojas sueltas sobre un fondo liso**, de una sola región (Sargodha, Pakistán). Una foto
  en el árbol, con otras hojas atrás, no funciona: el sistema no sabría qué es hoja y qué es fondo.
- El dataset tiene **pocas hojas sanas** (58) y **errores de etiqueta** (las 7 hojas en dos
  carpetas); puede haber otros que no detectamos.
- Las clases se fotografiaron en condiciones distintas (ver *Controles*). Corregimos lo que pudimos,
  pero parte del brillo de la foto todavía puede influir.
- Con dibujos, el sistema reconoce **colores y manchas**, no la forma de la hoja: no rechaza un
  dibujo que no sea una hoja.
