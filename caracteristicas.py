"""Convierte una foto (o un dibujo) de una hoja de cítrico en un vector de números.

Pasos, todos con funciones de OpenCV, scikit-image y NumPy:
  0. Leer la imagen, llevarla a 256 x 256 píxeles, separar la HOJA del FONDO
     (mascara_hoja) y corregir el color con el fondo (corregir_color). Todo se
     mide SOLO dentro de la hoja: así el modelo no aprende el color del papel o
     de la mesa donde se sacó cada foto.
  1. Color      histogramas de tono / saturación / brillo, promedios en el espacio
                Lab y proporción de cada tipo de color (verde, amarillo, marrón, negro)
  2. Textura    matriz de co-ocurrencia de grises (GLCM) y patrones binarios locales (LBP)
  3. Manchas    cuántas manchas oscuras hay dentro de la hoja, de qué tamaño, y cuánto
                amarillo las rodea (el "halo" típico de la cancrosis)
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

LADO = 256   # casi todas las fotos de Rauf ya vienen en 256 x 256


def leer_imagen(ruta):
    """Lee PNG o JPG (también con tildes o espacios en la ruta), pone el fondo
    transparente en blanco, lo hace cuadrado y lo lleva a LADO x LADO."""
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
    if h != w:                                          # completar a un cuadrado con el color del borde
        lado = max(h, w)
        borde = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), axis=0)
        cuadrado = np.empty((lado, lado, 3), np.uint8)
        cuadrado[:] = borde.astype(np.uint8)
        cuadrado[(lado - h) // 2:(lado - h) // 2 + h, (lado - w) // 2:(lado - w) // 2 + w] = img
        img = cuadrado
    return cv2.resize(img, (LADO, LADO), interpolation=cv2.INTER_AREA)


def mascara_hoja(img):
    """Blanco = hoja, negro = fondo.

    El fondo de las fotos es gris, blanco o lila: poco color (saturación baja).
    La hoja tiene color (verde o amarillo) o es muy oscura (manchas negras).
    Se queda con la zona más grande y le rellena los agujeros."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    umbral, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)   # umbral automático
    umbral = min(max(umbral, 45), 110)
    hoja = ((s > umbral) | (v < 70)).astype(np.uint8) * 255
    hoja = cv2.morphologyEx(hoja, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    hoja = cv2.morphologyEx(hoja, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contornos, _ = cv2.findContours(hoja, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    relleno = np.zeros_like(hoja)
    if contornos:
        cv2.drawContours(relleno, [max(contornos, key=cv2.contourArea)], -1, 255, -1)
    return relleno


def corregir_color(img, mascara):
    """Balance de blancos usando el fondo: si el fondo salió lila o amarillento por
    la luz, se ajustan los tres canales para que quede gris neutro. Así el color de
    la hoja no depende de la lámpara con que se sacó la foto. En un dibujo con fondo
    blanco no cambia nada."""
    fondo = mascara == 0
    if fondo.sum() < 0.05 * fondo.size:            # casi no hay fondo: no se toca
        return img
    color_fondo = np.median(img[fondo], axis=0).astype(float) + 1e-6
    ganancia = color_fondo.mean() / color_fondo     # cuánto subir o bajar cada canal B, G, R
    return np.clip(img * ganancia, 0, 255).astype(np.uint8)


def tipos_de_color(hsv):
    """Clasifica cada píxel en un tipo de color (tono H de 0 a 180 en OpenCV)."""
    h, s, v = (hsv[..., i].astype(float) for i in range(3))
    return {
        "verde_oscuro": (h >= 35) & (h <= 90) & (s > 50) & (v >= 70) & (v < 140),
        "verde_claro": (h >= 35) & (h <= 90) & (s > 50) & (v >= 140),
        "amarillo": (h >= 18) & (h < 35) & (s > 60) & (v >= 120),
        "marron": (h < 22) & (s > 60) & (v >= 50) & (v < 170),
        "negro": v < 60,
    }


NOMBRES = (
    [f"hist_{c}_{i}" for c in "HSV" for i in range(8)]
    + [f"lab_{c}_{e}" for c in "Lab" for e in ["media", "desvio"]]
    + [f"prop_{n}" for n in ["verde_oscuro", "verde_claro", "amarillo", "marron", "negro"]]
    + ["glcm_contraste", "glcm_homogeneidad", "glcm_energia", "glcm_correlacion"]
    + [f"lbp_{i}" for i in range(10)]
    + ["n_manchas", "tamano_medio_mancha", "prop_manchas", "amarillo_alrededor"]
)


# Para los dibujos de Paint se usan solo las características de COLOR y MANCHAS.
# Un dibujo tiene colores planos: no tiene la textura de una foto (GLCM, LBP) ni sus
# tonos exactos (histogramas finos), y con esos números el modelo de fotos se confunde.
COLUMNAS_DIBUJO = ([n for n in NOMBRES if n.startswith(("lab_", "prop_"))]
                   + ["n_manchas", "tamano_medio_mancha", "amarillo_alrededor"])


def es_dibujo(img, mascara):
    """True si la imagen parece un dibujo de Paint y no una foto.

    En un dibujo, casi todos los píxeles de la hoja tienen EXACTAMENTE el mismo color
    que su vecino (relleno con el balde). En una foto eso pasa en menos del 15 %
    de los píxeles, porque la cámara siempre agrega pequeñas variaciones."""
    a, b = img[:, 1:].astype(int), img[:, :-1].astype(int)
    iguales = (a == b).all(axis=2)
    dentro = mascara[:, 1:] > 0
    return dentro.any() and iguales[dentro].mean() > 0.5


def extraer_caracteristicas(img, mascara=None):
    """Devuelve un vector con len(NOMBRES) números para una imagen ya preparada."""
    if mascara is None:
        mascara = mascara_hoja(img)
    img = corregir_color(img, mascara)
    hoja = mascara > 0
    n = max(hoja.sum(), 1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Color (solo dentro de la hoja)
    hist = np.concatenate([cv2.calcHist([hsv], [c], mascara, [8], [0, r]).ravel() / n
                           for c, r in [(0, 180), (1, 256), (2, 256)]])
    pix_lab = lab[hoja].astype(float) if hoja.any() else lab.reshape(-1, 3).astype(float)
    estad_lab = np.ravel([[pix_lab[:, c].mean(), pix_lab[:, c].std()] for c in range(3)])
    tipos = tipos_de_color(hsv)
    props = np.array([(t & hoja).sum() / n for t in tipos.values()])

    # 2. Textura: el fondo se pinta con el gris medio de la hoja para que no cuente
    gris_hoja = gris.copy()
    if hoja.any():
        gris_hoja[~hoja] = int(gris[hoja].mean())
    glcm = graycomatrix(gris_hoja, [1, 3], [0, np.pi / 2], levels=256, symmetric=True, normed=True)
    textura = np.array([graycoprops(glcm, p).mean()
                        for p in ["contrast", "homogeneity", "energy", "correlation"]])
    lbp = local_binary_pattern(gris, 8, 1, "uniform")
    lbp_hist, _ = np.histogram(lbp[hoja] if hoja.any() else lbp, bins=10, range=(0, 10), density=True)

    # 3. Manchas: zonas marrones o negras dentro de la hoja (sin el borde)
    interior = cv2.erode(mascara, np.ones((7, 7), np.uint8)) > 0
    oscuro = (interior & (tipos["marron"] | tipos["negro"])).astype(np.uint8)
    oscuro = cv2.morphologyEx(oscuro, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(oscuro)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas >= 4]                       # ignora puntitos de 1-3 píxeles (ruido)
    # "halo": anillo de 4 píxeles alrededor de cada mancha; qué parte es amarilla
    anillo = (cv2.dilate(oscuro, np.ones((9, 9), np.uint8)) > 0) & ~(oscuro > 0) & hoja
    halo = (anillo & tipos["amarillo"]).sum() / max(anillo.sum(), 1)
    manchas = [len(areas), areas.mean() / n if len(areas) else 0, oscuro.sum() / n, halo]

    return np.concatenate([hist, estad_lab, props, textura, lbp_hist, manchas])
