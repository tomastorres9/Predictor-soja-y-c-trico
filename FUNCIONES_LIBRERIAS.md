# Funciones de librerías usadas en la parte de cítricos

Las funciones de scikit-learn para entrenar y evaluar (`SVC`, `RandomForestClassifier`,
`KNeighborsClassifier`, `StratifiedKFold`, `GridSearchCV`, `classification_report`, `predict`,
`decision_function`, `joblib.dump/load`) son **las mismas que en soja** y están explicadas en el
`FUNCIONES_LIBRERIAS.md` de esa parte. Acá van las que son **nuevas**: las de imágenes y las de
la limpieza de datos. Los gráficos (`graficos.py`) no están incluidos.

## Librerías nuevas

| Librería | Para qué la usamos |
| --- | --- |
| `opencv-python` (`cv2`) | Leer imágenes, cambiar de espacio de color, achicar, máscaras, contornos, manchas |
| `scikit-image` (`skimage`) | Textura: matriz de co-ocurrencia (GLCM) y patrones binarios locales (LBP) |
| `numpy` | Las imágenes son matrices de NumPy: cuentas, máscaras y promedios |
| `scipy` | Agrupar las fotos repetidas de la misma hoja |
| `urllib`, `zipfile`, `shutil` (incluidas en Python) | Descargar el ZIP, abrirlo y copiar archivos |

---

## `descargar_datos.py`

#### `urllib.request.urlopen(pedido)` y `shutil.copyfileobj(origen, destino)`
Abre la dirección de Mendeley y copia lo que llega, de a pedazos, a un archivo en disco.

#### `zipfile.ZipFile(ruta)`, `z.namelist()` y `z.open(nombre)`
Abre el ZIP sin descomprimirlo entero, lista los archivos que tiene y abre uno por uno los que
nos interesan (las hojas de 4 clases) para copiarlos a `datos/<clase>/`.

---

## `caracteristicas.py`: de imagen a números

### Leer y preparar

#### `cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_UNCHANGED)`
Lee una imagen. Se usa en vez de `cv2.imread` porque `imread` falla en Windows si la ruta tiene
tildes o eñes. Devuelve una matriz de alto × ancho × 3 (canales **B, G, R**: OpenCV guarda el
azul primero) o × 4 si el PNG tiene transparencia.

#### `cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)`
Lleva todas las imágenes al mismo tamaño. `INTER_AREA` promedia píxeles al achicar, así no se
pierden detalles chicos como las manchitas.

#### `cv2.cvtColor(img, cv2.COLOR_BGR2HSV)` / `COLOR_BGR2LAB` / `COLOR_BGR2GRAY`
Cambia la forma de describir cada color:
- **HSV**: tono (H, de 0 a 180 en OpenCV: 0 rojo, 30 amarillo, 60 verde), saturación (S, cuánto
  color tiene) y brillo (V). Sirve para decir "esto es amarillo" o "esto casi no tiene color".
- **Lab**: L = luminosidad, a = de verde a rojo, b = de azul a amarillo. Las distancias en Lab se
  parecen a cómo vemos las diferencias de color.
- **Gris**: un solo canal, para medir textura.

### Separar la hoja del fondo (`mascara_hoja`)

#### `cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`
Método de Otsu: busca solo el valor de saturación que mejor separa dos grupos (fondo sin color /
hoja con color). Devuelve ese umbral.

#### `cv2.morphologyEx(mascara, cv2.MORPH_OPEN / cv2.MORPH_CLOSE, núcleo)`
Limpieza de la máscara. **Apertura** borra puntitos sueltos de ruido; **cierre** tapa agujeritos
y grietas.

#### `cv2.findContours(...)`, `cv2.contourArea(c)` y `cv2.drawContours(..., -1)`
Encuentra los contornos de las zonas blancas, se queda con el de mayor área (la hoja) y lo pinta
relleno: así una mancha oscura en el medio de la hoja no queda como "agujero".

### Corregir el color (`corregir_color`)

#### `np.median(img[fondo], axis=0)`
Color típico del fondo (la mediana ignora sombras y basuritas). Después se multiplica cada canal
para que ese fondo quede gris neutro: es un **balance de blancos**.

### Color

#### `cv2.calcHist([hsv], [canal], mascara, [8], [0, rango])`
Histograma de un canal **solo dentro de la máscara**: cuántos píxeles de la hoja caen en cada uno
de 8 rangos. Se divide por el total de píxeles de la hoja para que no dependa del tamaño.

#### Comparaciones de NumPy: `(h >= 35) & (h <= 90) & (s > 50)`
Devuelven una matriz de `True/False` (una máscara). `&` es "y", `|` es "o", `~` es "no".
`(máscara & hoja).sum() / n` = qué parte de la hoja es de ese color.

### Textura

#### `graycomatrix(gris, [1, 3], [0, np.pi / 2], levels=256, symmetric=True, normed=True)` (skimage)
Matriz de co-ocurrencia (GLCM): cuenta cuántas veces un gris aparece al lado de otro, a 1 y 3
píxeles de distancia, en horizontal y vertical.

#### `graycoprops(glcm, "contrast" / "homogeneity" / "energy" / "correlation")` (skimage)
Resume la GLCM en 4 números: **contraste** (cambios bruscos de gris, como manchas), **homogeneidad**
(zonas parejas), **energía** (textura repetitiva) y **correlación** (qué tan predecible es un píxel
a partir de su vecino).

#### `local_binary_pattern(gris, 8, 1, "uniform")` (skimage)
LBP: compara cada píxel con sus 8 vecinos y anota un código según cuáles son más claros. Hay 10
códigos "uniformes" (zona lisa, borde, punta, punto...). El histograma de esos códigos describe la
textura de la hoja.

### Manchas

#### `cv2.erode(mascara, np.ones((7, 7)))`
Achica la máscara 3 píxeles para ignorar el borde de la hoja (si no, la sombra del borde contaría
como mancha).

#### `cv2.connectedComponentsWithStats(mascara_oscura)`
Encuentra cada zona conectada (cada mancha) y devuelve su área. De ahí salen la cantidad de manchas
y su tamaño medio.

#### `cv2.dilate(manchas, np.ones((9, 9)))`
Agranda las manchas 4 píxeles. Restando la mancha original queda un anillo alrededor: se mide qué
parte de ese anillo es amarilla (el **halo** típico de la cancrosis).

---

## `datos.py`: limpieza y división

#### `cv2.boundingRect(mascara)`
Rectángulo más chico que contiene la hoja. Se recorta y se achica a 24 × 24: una "miniatura" que
casi no cambia si la misma hoja se fotografió dos veces un poco corrida.

#### `np.abs(m - fila).mean(axis=1)`
Diferencia promedio entre la miniatura de una foto y las de todas las demás. Por debajo de 5 se
considera la misma hoja.

#### `connected_components(misma_hoja, directed=False)` (scipy.sparse.csgraph)
Arma grupos: si A se parece a B y B a C, las tres son la misma hoja. Devuelve un número de grupo
por foto.

#### `tabla.groupby("hoja")["clase"].nunique()` (pandas)
Cuántas clases distintas tiene cada grupo. Si son más de 1, la misma hoja tiene dos etiquetas.

#### `tabla.duplicated(subset="hoja")` (pandas)
`True` en la segunda, tercera... foto de cada hoja: esas son las que se descartan.

#### `train_test_split(X, y, archivos, test_size=0.20, stratify=y, random_state=semilla)` (sklearn)
Divide en 80 % entrenamiento y 20 % prueba. `stratify=y` mantiene la proporción de cada clase en
las dos partes. Se le pasan también los nombres de archivo para saber qué fotos quedaron en prueba.

---

## `entrenar_citricos.py` y `probar_citrico.py`

#### `StandardScaler()`, `escalador.fit_transform(X_ent)` y `escalador.transform(X_prueba)` (sklearn.preprocessing)
Lleva cada característica a media 0 y desvío 1. Hace falta porque están en escalas muy distintas
(un histograma va de 0 a 1, el contraste GLCM llega a cientos) y el SVM y el k-NN miden
distancias. Igual que el OneHotEncoder de soja: `fit` **solo con el entrenamiento**, la prueba y
las imágenes nuevas solo `transform`.

#### `X_ent[COLUMNAS_DIBUJO]` (pandas)
Se queda con las 15 columnas de color y manchas para el segundo SVM (el de los dibujos).

#### `es_dibujo`: `(a == b).all(axis=2)` (numpy)
Compara cada píxel con su vecino de la derecha en los 3 canales. En un dibujo de Paint casi todos
son iguales (relleno plano); en una foto, menos del 15 %.
