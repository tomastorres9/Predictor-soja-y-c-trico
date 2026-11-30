"""Convierte un dibujo en un vector de números (características).

Cuatro grupos, todos con funciones de OpenCV, scikit-image y NumPy:
  1. Color      histogramas de tono/saturación/brillo y proporción de cada color
  2. Textura    matriz de co-ocurrencia de grises (GLCM) y patrones binarios locales (LBP)
  3. Forma      del objeto dibujado: alargamiento, convexidad, redondez, entrantes...
                (sirve para decidir si es una hoja de soja o no)
  4. Manchas    cuántas zonas que no son verdes hay dentro del objeto y de qué tamaño
                (sirve para distinguir las enfermedades)
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

LADO = 320


def leer_imagen(ruta):
    """Lee un PNG/JPG, pone el fondo transparente en blanco, lo hace cuadrado y lo
    lleva a LADO x LADO píxeles sin deformarlo."""
    img = cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    return preparar(img)


def preparar(img):
    if img.ndim == 2:                                   # escala de grises
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:                               # PNG con transparencia
        alfa = img[:, :, 3:4] / 255.0
        img = (img[:, :, :3] * alfa + 255 * (1 - alfa)).astype(np.uint8)
    h, w = img.shape[:2]
    lado = max(h, w)                                     # completar con blanco a un cuadrado
    cuadrado = np.full((lado, lado, 3), 255, np.uint8)
    cuadrado[(lado - h) // 2:(lado - h) // 2 + h, (lado - w) // 2:(lado - w) // 2 + w] = img
    return cv2.resize(cuadrado, (LADO, LADO), interpolation=cv2.INTER_AREA)


def mascara_objeto(img):
    """Blanco = lo que está dibujado; negro = el fondo blanco."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dibujado = ((hsv[:, :, 1] > 35) | (hsv[:, :, 2] < 200)).astype(np.uint8) * 255
    dibujado = cv2.morphologyEx(dibujado, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contornos, _ = cv2.findContours(dibujado, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    relleno = np.zeros_like(dibujado)
    cv2.drawContours(relleno, contornos, -1, 255, -1)     # rellena los huecos internos
    return relleno


def _tipos_de_color(hsv):
    h, s, v = (hsv[..., i].astype(float) for i in range(3))
    con_color = s > 60
    return {
        "verde": con_color & (h >= 33) & (h <= 85) & (v > 70),
        "amarillo_palido": (h >= 18) & (h < 33) & (s > 40) & (v > 180),
        "marron_rojizo": con_color & ((h < 20) | (h > 170)) & (v < 200),
        "violeta": con_color & (h >= 125) & (h <= 170),
        "gris_claro": (s <= 70) & (v > 120) & (v < 235),
        "oscuro": v < 70,
    }


NOMBRES = (
    [f"hist_{c}_{i}" for c in "HSV" for i in range(8)]
    + [f"prop_{n}" for n in ["verde", "amarillo_palido", "marron_rojizo", "violeta", "gris_claro", "oscuro"]]
    + ["glcm_contraste", "glcm_homogeneidad", "glcm_energia", "glcm_correlacion"]
    + [f"lbp_{i}" for i in range(10)]
    + ["area", "alargamiento", "solidez", "redondez", "extension", "entrantes",
       "n_objetos", "verde_del_objeto"]
    + ["n_manchas", "tamano_medio_mancha", "prop_no_verde"]
)


def extraer_caracteristicas(img):
    mascara = mascara_objeto(img)
    obj = mascara > 0
    n = max(obj.sum(), 1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Color (dentro del objeto dibujado)
    hist = np.concatenate([cv2.calcHist([hsv], [c], mascara, [8], [0, r]).ravel() / n
                           for c, r in [(0, 180), (1, 256), (2, 256)]])
    tipos = _tipos_de_color(hsv)
    props = np.array([(t & obj).sum() / n for t in tipos.values()])

    # 2. Textura
    glcm = graycomatrix(gris, [1], [0, np.pi / 2], levels=256, symmetric=True, normed=True)
    textura = np.array([graycoprops(glcm, p).mean()
                        for p in ["contrast", "homogeneity", "energy", "correlation"]])
    lbp = local_binary_pattern(gris, 8, 1, "uniform")
    lbp_hist, _ = np.histogram(lbp[obj] if obj.any() else lbp, bins=10, range=(0, 10), density=True)

    # 3. Forma del objeto más grande
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    grandes = [c for c in contornos if cv2.contourArea(c) > 0.01 * LADO * LADO]
    if grandes:
        # Forma medida sobre TODO lo dibujado (folíolos separados cuentan juntos)
        todos = np.vstack(grandes)
        area = sum(cv2.contourArea(g) for g in grandes)
        (_, _), (w, h), _ = cv2.minAreaRect(todos)
        casco = cv2.convexHull(todos)
        perimetro = sum(cv2.arcLength(g, True) for g in grandes)
        x, y, bw, bh = cv2.boundingRect(todos)
        c = max(grandes, key=cv2.contourArea)       # los entrantes, sobre la pieza mayor
        try:
            defectos = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False))
        except cv2.error:
            defectos = None
        if defectos is None:
            profundos = 0
        else:   # cada fila: inicio, fin, punto más lejano, profundidad (x 256)
            profundidad = defectos.reshape(-1, 4)[:, 3] / 256
            profundos = int((profundidad > 0.06 * np.sqrt(cv2.contourArea(c))).sum())
        forma = [area / LADO ** 2,
                 max(w, h) / max(min(w, h), 1),                     # alargamiento
                 area / max(cv2.contourArea(casco), 1),             # solidez (convexidad)
                 4 * np.pi * area / max(perimetro ** 2, 1),         # redondez
                 area / max(bw * bh, 1),                            # cuánto llena su rectángulo
                 profundos,                                         # entrantes profundos (folíolos)
                 len(grandes),
                 (tipos["verde"] & obj).sum() / n]
    else:
        forma = [0, 0, 0, 0, 0, 0, 0, 0]

    # 4. Manchas: zonas no verdes dentro del objeto. Se ignora una franja de
    #    3 píxeles junto al borde para no confundir el contorno con una mancha.
    interior = cv2.erode(mascara, np.ones((7, 7), np.uint8)) > 0
    no_verde = (interior & ~tipos["verde"] & (hsv[:, :, 2] > 40)).astype(np.uint8)
    k, _, stats, _ = cv2.connectedComponentsWithStats(no_verde)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas >= 1]
    manchas = [len(areas), areas.mean() / n if len(areas) else 0, no_verde.sum() / n]

    return np.concatenate([hist, props, textura, lbp_hist, forma, manchas])
