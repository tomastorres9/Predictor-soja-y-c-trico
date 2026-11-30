# Prueba del sistema con dibujos de Paint

Código aparte del prototipo principal. Sirve para probar el sistema **de punta a punta con una
imagen**: dibujan una hoja de soja en Paint, y el sistema responde

1. **¿Es una hoja de soja?** (modelo 1: hoja de soja / otra cosa)
2. **Si lo es, ¿qué enfermedad tiene?** (modelo 2: sana, roya asiática, mancha ojo de rana,
   mildiu o tizón por Cercospora)

```
dibujo ──► características (color, textura, forma, manchas) ──► SVM 1: ¿hoja de soja?
                                                                   │ sí
                                                                   ▼
                                                                SVM 2: ¿qué enfermedad?
```

## Cómo usarlo

```bash
pip install -r requirements.txt
python entrenar_dibujos.py                # una sola vez (~2 min): genera dibujos y entrena
python probar_dibujo.py mi_dibujo.png     # prueba un dibujo
python probar_dibujo.py ejemplos/roya.png # o uno de los ejemplos
```

Sin argumentos, `probar_dibujo.py` busca `mi_dibujo.png` en esta carpeta. Se abre una ventana
con el dibujo, la zona que analizó el sistema y los colores que midió; el resultado también se
guarda en `resultados/resultado_dibujo.png`.

## Cómo dibujar

- Fondo blanco y **una** hoja de soja verde: tres folíolos ovalados (sueltos o unidos por un
  cabito) o un solo folíolo. Rellenarla con el balde de pintura y que ocupe buena parte del lienzo.
- Encima, los síntomas con el pincel:

| Enfermedad | Cómo dibujarla |
| --- | --- |
| sana | nada, la hoja verde lisa |
| roya asiática | muchos puntitos chicos marrón o rojo oscuro |
| mancha ojo de rana | manchas redondas gris o crema con borde oscuro |
| mildiu | zonas grandes amarillas o crema |
| tizón por Cercospora | zonas grandes violetas, o marrones grandes |

- Guardar como **PNG**.

## Archivos

| Archivo | Qué hace |
| --- | --- |
| `generar_dibujos.py` | Dibuja por código hojas de soja (con cada síntoma) y cosas que no son hojas: círculos, rectángulos, garabatos, estrellas, árboles, flores, casas |
| `caracteristicas.py` | Convierte una imagen en 55 números: color, textura (GLCM, LBP), forma (alargamiento, convexidad, redondez, entrantes) y manchas (cantidad y tamaño de zonas no verdes) |
| `entrenar_dibujos.py` | Genera 300 dibujos por clase, 80 % / 20 %, StandardScaler, SVM con validación cruzada de 5 folds; guarda los dos modelos y un mosaico de ejemplos |
| `probar_dibujo.py` | Clasifica un dibujo y muestra el resultado |
| `ejemplos/` | Dibujos de prueba hechos con otro código que imita trazos a mano (no con `generar_dibujos.py`) |

## Qué tan bien funciona

- Con dibujos del generador que no vio al entrenar: 98 % de exactitud en ambos modelos.
- Con 15 dibujos hechos de otra forma (contorno tembloroso, colores de la paleta de Paint, lienzo
  no cuadrado): acertó 14. Reconoció las 10 hojas y su enfermedad, y rechazó una carita, un árbol
  y un sol; el error fue un **pez verde**, que tomó por hoja sana (`ejemplos/no_es_hoja_pez.png`).
  Esos dibujos los hizo Claude por código; la prueba de verdad es con dibujos de ustedes.

## Limitaciones (importante para la presentación)

- **No reconoce enfermedades reales.** Aprendió los dibujos de `generar_dibujos.py`. Demuestra que
  el sistema completo funciona (imagen → características → clasificador → respuesta), no que
  diagnostique fotos de campo.
- Decide "es una hoja de soja" por **color verde y forma**: algo verde con forma de hoja (como el pez)
  lo engaña.
- Si el síntoma se dibuja distinto a la tabla de arriba (otro color, otro tamaño), puede equivocarse.
