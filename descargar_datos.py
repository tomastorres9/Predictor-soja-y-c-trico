"""Descarga el dataset de cítricos de Rauf et al. (2019) y deja las fotos de HOJAS
ordenadas en  datos/<clase>/ .

Fuente (referencia [7] del TP):
  Rauf, H. T. et al. (2019). A citrus fruits and leaves dataset for detection and
  classification of citrus diseases through machine learning. Data in Brief, 26, 104340.
  Mendeley Data, doi:10.17632/3f83gxmv57.2  (licencia CC BY 4.0)

El ZIP (67 MB) trae fotos de frutos y de hojas. Usamos solo las HOJAS de 4 clases,
como dice la propuesta. Melanosis queda afuera porque tiene solo 13 fotos, sacadas en
el campo con otro fondo (el modelo aprendería el fondo, no la enfermedad).

Uso:  python descargar_datos.py          (una sola vez)
"""
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://data.mendeley.com/public-files/datasets/3f83gxmv57/files/"
       "53398b67-6f0e-4a67-8384-e2b574b2ebf4/file_downloaded")
CARPETA = Path(__file__).parent / "datos"
ZIP = CARPETA / "Citrus.zip"

# carpeta original dentro del ZIP  ->  nombre que usamos en el TP
CLASES = {"healthy": "sana", "Black spot": "mancha_negra",
          "canker": "cancrosis", "greening": "hlb"}


def descargar():
    CARPETA.mkdir(exist_ok=True)
    if ZIP.exists():
        print(f"Ya existe {ZIP}, no se descarga de nuevo.")
        return
    print("Descargando el dataset de Rauf et al. (67 MB), puede tardar unos minutos...")
    pedido = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(pedido) as respuesta, open(ZIP, "wb") as archivo:
        shutil.copyfileobj(respuesta, archivo)
    print(f"Listo: {ZIP.stat().st_size / 1e6:.1f} MB")


def ordenar():
    with zipfile.ZipFile(ZIP) as z:
        for original, nueva in CLASES.items():
            destino = CARPETA / nueva
            if destino.exists():
                shutil.rmtree(destino)
            destino.mkdir()
            nombres = sorted(n for n in z.namelist()
                             if n.startswith(f"Citrus/Leaves/{original}/")
                             and n.lower().endswith((".png", ".jpg", ".jpeg")))
            for i, nombre in enumerate(nombres, start=1):
                extension = Path(nombre).suffix.lower()
                with z.open(nombre) as origen, open(destino / f"{nueva}_{i:03d}{extension}", "wb") as fin:
                    shutil.copyfileobj(origen, fin)
            print(f"  {nueva:<13s} {len(nombres):4d} fotos  (carpeta original: {original})")


if __name__ == "__main__":
    descargar()
    print("Ordenando las fotos de hojas:")
    ordenar()
    print(f"Fotos listas en {CARPETA}")
