"""Genera dibujos "estilo Paint" para entrenar el sistema de prueba.

Como no usamos fotos reales, el modelo aprende de dibujos que hace este código:
  - Hojas de soja (trifoliadas, o un solo folíolo) en verde liso sobre fondo blanco,
    con los síntomas de cada enfermedad pintados encima.
  - Dibujos que NO son hojas de soja (círculos, rectángulos, garabatos, estrellas...),
    para que el sistema aprenda a decir "esto no es una hoja de soja".

Convención de síntomas (la misma que usamos para dibujar a mano):
  sana                 hoja verde lisa
  roya                 muchos puntitos chicos marrón rojizo
  mancha ojo de rana   manchas redondas grises o castaño claro con borde marrón oscuro
  mildiu               zonas grandes amarillo pálido
  tizón por Cercospora zonas grandes violáceas o bronceadas, más oscuras

IMPORTANTE: esto prueba que el sistema completo funciona (imagen -> características
-> clasificador -> respuesta), pero no reconoce enfermedades reales: aprende los
dibujos de este archivo.
"""
import cv2
import numpy as np

LIENZO = 400
ENFERMEDADES = ["sana", "roya", "mancha_ojo_de_rana", "mildiu", "tizon_por_cercospora"]


# Colores de la paleta estándar de Paint (en BGR), para que el modelo también los conozca
PAINT = {
    "verde": [(76, 177, 34), (29, 230, 181)],                      # Verde, Lima
    "marron_rojizo": [(87, 122, 185), (21, 0, 136), (36, 28, 237)],  # Marrón, Rojo oscuro, Rojo
    "gris": [(127, 127, 127), (195, 195, 195), (176, 228, 239)],   # Gris, Gris claro, Crema
    "amarillo": [(0, 242, 255), (176, 228, 239), (14, 201, 255)],  # Amarillo, Crema, Dorado
    "violeta": [(164, 73, 163), (231, 191, 200)],                  # Violeta, Lavanda
    "oscuro": [(0, 0, 0), (21, 0, 136)],                           # Negro, Rojo oscuro
}


def _paint_o(azar, paleta, alternativa, prob=0.4):
    """Con probabilidad prob devuelve un color de la paleta de Paint; si no, alternativa()."""
    if azar.random() < prob:
        return tuple(int(c) for c in PAINT[paleta][azar.integers(len(PAINT[paleta]))])
    return alternativa()


def _color_hsv(azar, h, s, v):
    """Devuelve un color BGR a partir de rangos de tono, saturación y brillo."""
    hsv = np.uint8([[[azar.integers(*h), azar.integers(*s), azar.integers(*v)]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def _foliolo(mascara, centro, largo, ancho, angulo, temblor=0.0, azar=None):
    """Dibuja un folíolo ovalado (con la punta un poco más fina) en la máscara.
    temblor > 0 hace el borde irregular, como un trazo a mano alzada."""
    t = np.linspace(0, 2 * np.pi, 60)
    x = ancho * np.sin(t) * (1 - 0.25 * np.cos(t))      # más angosto hacia la punta
    y = -largo * np.cos(t)
    if temblor > 0:
        x = x + azar.normal(0, temblor, t.size)
        y = y + azar.normal(0, temblor, t.size)
    a = np.deg2rad(angulo)
    xr = centro[0] + x * np.cos(a) - y * np.sin(a)
    yr = centro[1] + x * np.sin(a) + y * np.cos(a)
    cv2.fillPoly(mascara, [np.stack([xr, yr], 1).astype(np.int32)], 255)


def _forma_hoja(azar):
    """Máscara (blanco = hoja) de una hoja trifoliada o de un solo folíolo."""
    m = np.zeros((LIENZO, LIENZO), np.uint8)
    escala = azar.uniform(0.6, 1.0)
    giro = azar.uniform(-35, 35)
    c = np.array([LIENZO / 2, LIENZO / 2 + 40 * escala])
    grosor = max(3, int(6 * escala))
    temblor = azar.choice([0.0, azar.uniform(1, 4)])          # borde liso o tembloroso
    unidos = azar.random() < 0.6                              # folíolos unidos por pecíolos o sueltos
    if azar.random() < 0.6:                                   # trifoliada
        largo, ancho = 75 * escala, 40 * escala * azar.uniform(0.8, 1.1)
        separacion = azar.uniform(0.9, 1.5) if unidos else azar.uniform(1.15, 1.6)
        lateral = azar.uniform(55, 80)
        for ang, dist in [(0, 1.0), (-lateral, 0.85), (lateral, 0.85)]:
            a = np.deg2rad(ang + giro)
            direccion = np.array([np.sin(a), -np.cos(a)])
            centro = c + separacion * dist * largo * direccion
            _foliolo(m, centro, largo, ancho, ang + giro, temblor, azar)
            if unidos:                                        # pecíolo de cada folíolo
                base = centro - largo * direccion
                cv2.line(m, tuple(c.astype(int)), tuple(base.astype(int)), 255, grosor)
        fin = c + 90 * escala * np.array([np.sin(np.deg2rad(giro + 180)), -np.cos(np.deg2rad(giro + 180))])
        cv2.line(m, tuple(c.astype(int)), tuple(fin.astype(int)), 255, grosor)
    else:                                                     # un solo folíolo
        _foliolo(m, (LIENZO / 2, LIENZO / 2), 150 * escala, 75 * escala * azar.uniform(0.75, 1.05), giro,
                 temblor, azar)
        if azar.random() < 0.5:                               # con su cabito
            a = np.deg2rad(giro)
            p1 = np.array([LIENZO / 2, LIENZO / 2]) + 150 * escala * np.array([-np.sin(a), np.cos(a)])
            cv2.line(m, tuple(p1.astype(int)), tuple((p1 + 40 * np.array([-np.sin(a), np.cos(a)])).astype(int)), 255, grosor)
    return m


def _manchas(img, hoja, azar, n, radio, color, borde=None, irregular=False):
    """Pinta n manchas dentro de la hoja."""
    ys, xs = np.nonzero(hoja)
    capa = img.copy()
    for _ in range(n):
        k = azar.integers(len(xs))
        r = int(azar.integers(*radio))
        if irregular:
            ejes = (r, int(r * azar.uniform(0.5, 1.0)))
            cv2.ellipse(capa, (int(xs[k]), int(ys[k])), ejes, azar.uniform(0, 180), 0, 360, color(), -1)
        else:
            cv2.circle(capa, (int(xs[k]), int(ys[k])), r, color(), -1)
            if borde is not None:
                cv2.circle(capa, (int(xs[k]), int(ys[k])), r, borde(), max(1, r // 4))
    img[hoja > 0] = capa[hoja > 0]          # los síntomas quedan solo sobre la hoja


def dibujar_hoja(enfermedad, azar):
    """Devuelve (imagen BGR) de una hoja de soja con la enfermedad indicada."""
    img = np.full((LIENZO, LIENZO, 3), int(azar.integers(245, 256)), np.uint8)
    hoja = _forma_hoja(azar)
    img[hoja > 0] = _paint_o(azar, "verde", lambda: _color_hsv(azar, (35, 75), (110, 230), (110, 210)))

    if azar.random() < 0.6:                                                 # nervaduras
        oscuro = _color_hsv(azar, (35, 75), (150, 255), (60, 120))
        ys, xs = np.nonzero(hoja)
        for _ in range(azar.integers(1, 4)):
            p1, p2 = azar.integers(len(xs), size=2)
            cv2.line(img, (int(xs[p1]), int(ys[p1])), (int(xs[p2]), int(ys[p2])), oscuro, 2)
        img[hoja == 0] = img[0, 0]

    if enfermedad == "roya":
        _manchas(img, hoja, azar, azar.integers(40, 160), (1, 4),
                 lambda: _paint_o(azar, "marron_rojizo", lambda: _color_hsv(azar, (5, 18), (120, 230), (90, 170))))
    elif enfermedad == "mancha_ojo_de_rana":
        _manchas(img, hoja, azar, azar.integers(5, 18), (6, 14),
                 lambda: _paint_o(azar, "gris", lambda: _color_hsv(azar, (10, 30), (10, 70), (150, 215))),
                 borde=lambda: _paint_o(azar, "oscuro", lambda: _color_hsv(azar, (5, 20), (150, 255), (40, 90))))
    elif enfermedad == "mildiu":
        _manchas(img, hoja, azar, azar.integers(3, 9), (14, 38),
                 lambda: _paint_o(azar, "amarillo", lambda: _color_hsv(azar, (22, 33), (70, 160), (215, 255))),
                 irregular=True)
    elif enfermedad == "tizon_por_cercospora":
        tonos = [((135, 165), (70, 170), (70, 150)),     # violáceo
                 ((8, 20), (110, 200), (90, 150))]       # bronceado
        _manchas(img, hoja, azar, azar.integers(2, 6), (25, 60),
                 lambda: _paint_o(azar, "violeta", lambda: _color_hsv(azar, *tonos[azar.integers(2)])),
                 irregular=True)

    if azar.random() < 0.5:                                                 # contorno
        contornos, _ = cv2.findContours(hoja, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        color = (0, 0, 0) if azar.random() < 0.5 else _color_hsv(azar, (35, 75), (150, 255), (40, 100))
        cv2.drawContours(img, contornos, -1, color, int(azar.integers(1, 4)))
    if azar.random() < 0.3:                                                 # suavizado leve
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def dibujar_otra_cosa(azar):
    """Devuelve un dibujo que NO es una hoja de soja."""
    img = np.full((LIENZO, LIENZO, 3), int(azar.integers(245, 256)), np.uint8)
    cualquier = lambda: _color_hsv(azar, (0, 180), (60, 255), (60, 230))
    verde = lambda: _paint_o(azar, "verde", lambda: _color_hsv(azar, (35, 75), (110, 230), (110, 210)))
    color = verde() if azar.random() < 0.5 else cualquier()   # muchas en verde, a propósito
    c = (int(azar.integers(130, 270)), int(azar.integers(130, 270)))
    tipo = azar.integers(9)
    if tipo == 0:                                               # círculo
        cv2.circle(img, c, int(azar.integers(60, 150)), color, -1)
    elif tipo == 1:                                             # rectángulo
        w, h = azar.integers(80, 300, size=2)
        cv2.rectangle(img, (c[0] - w // 2, c[1] - h // 2), (c[0] + w // 2, c[1] + h // 2), color, -1)
    elif tipo == 2:                                             # garabato
        pts = azar.integers(40, 360, size=(azar.integers(5, 15), 2)).astype(np.int32)
        cv2.polylines(img, [pts], False, color, int(azar.integers(3, 12)))
    elif tipo == 3:                                             # estrella
        ang = np.linspace(0, 2 * np.pi, 11)[:-1]
        r = np.where(np.arange(10) % 2 == 0, 150, 60) * azar.uniform(0.6, 1.0)
        pts = np.stack([c[0] + r * np.sin(ang), c[1] - r * np.cos(ang)], 1).astype(np.int32)
        cv2.fillPoly(img, [pts], color)
    elif tipo == 4:                                             # varias figuras chicas
        for _ in range(azar.integers(3, 9)):
            p = azar.integers(40, 360, size=2)
            cv2.circle(img, (int(p[0]), int(p[1])), int(azar.integers(10, 45)), cualquier(), -1)
    elif tipo == 5:                                             # polígono al azar
        pts = azar.integers(60, 340, size=(azar.integers(3, 7), 2)).astype(np.int32)
        cv2.fillPoly(img, [cv2.convexHull(pts)], color)
    elif tipo == 6:                                             # árbol: copa verde y tronco
        r = int(azar.integers(80, 140))
        tronco = PAINT["marron_rojizo"][0] if azar.random() < 0.5 else cualquier()
        cv2.rectangle(img, (c[0] - 20, c[1]), (c[0] + 20, c[1] + int(azar.integers(100, 180))), tronco, -1)
        cv2.circle(img, (c[0], c[1] - r // 2), r, verde(), -1)
    elif tipo == 7:                                             # flor: pétalos y centro
        r = int(azar.integers(30, 60)); petalo = cualquier()
        cv2.line(img, c, (c[0], c[1] + 170), verde(), 6)
        for k in range(int(azar.integers(5, 9))):
            a = 2 * np.pi * k / 7
            cv2.circle(img, (int(c[0] + r * np.cos(a)), int(c[1] + r * np.sin(a))), r // 2 + 8, petalo, -1)
        cv2.circle(img, c, r // 2, cualquier(), -1)
    else:                                                       # casa
        w = int(azar.integers(120, 220))
        cv2.rectangle(img, (c[0] - w // 2, c[1] - 20), (c[0] + w // 2, c[1] + w // 2 + 40), color, -1)
        techo = np.array([[c[0] - w // 2 - 20, c[1] - 20], [c[0] + w // 2 + 20, c[1] - 20], [c[0], c[1] - w // 2 - 60]])
        cv2.fillPoly(img, [techo.astype(np.int32)], cualquier())
    if azar.random() < 0.4:
        cv2.circle(img, c, int(azar.integers(10, 40)), cualquier(), -1)
    return img


def generar(n_por_clase, semilla):
    """Devuelve (imagenes, planta, enfermedad).

    planta: "hoja_de_soja" u "otra_cosa".  enfermedad: una de ENFERMEDADES, o None.
    """
    azar = np.random.default_rng(semilla)
    imagenes, planta, enfermedad = [], [], []
    for enf in ENFERMEDADES:
        for _ in range(n_por_clase):
            imagenes.append(dibujar_hoja(enf, azar)); planta.append("hoja_de_soja"); enfermedad.append(enf)
    for _ in range(n_por_clase * 2):
        imagenes.append(dibujar_otra_cosa(azar)); planta.append("otra_cosa"); enfermedad.append(None)
    return imagenes, planta, enfermedad
