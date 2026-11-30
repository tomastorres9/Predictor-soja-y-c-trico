"""Carga del dataset Soybean (Large) de UCI (referencia 8 de la propuesta).

Michalski, R. y Chilausky, R. (1980). Soybean (Large) [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5JG6Z  (CC BY 4.0)

Se usan los archivos originales de UCI, con su división oficial:
  datos/soybean-large.data  -> 307 plantas para ENTRENAR
  datos/soybean-large.test  -> 376 plantas para PROBAR

Cada fila es UNA PLANTA: primero la enfermedad y después 35 atributos
categóricos (síntomas en hojas, tallo, vainas, semillas, raíz y
condiciones del lote). En el archivo los valores están codificados
como números (0 = primer valor de la lista, 1 = el segundo, ...) y
"?" significa desconocido. Acá los traducimos a su etiqueta original
para que el código y los casos de prueba se puedan leer.
"""
from pathlib import Path

import pandas as pd

CARPETA_DATOS = Path(__file__).parent / "datos"

# Orden de los valores tomado de soybean-large.names (sección 7).
# La posición en cada lista es el código numérico del archivo.
CODIGOS = {
    "date": ["april", "may", "june", "july", "august", "september", "october"],
    "plant-stand": ["normal", "lt-normal"],
    "precip": ["lt-norm", "norm", "gt-norm"],
    "temp": ["lt-norm", "norm", "gt-norm"],
    "hail": ["yes", "no"],
    "crop-hist": ["diff-lst-year", "same-lst-yr", "same-lst-two-yrs", "same-lst-sev-yrs"],
    "area-damaged": ["scattered", "low-areas", "upper-areas", "whole-field"],
    "severity": ["minor", "pot-severe", "severe"],
    "seed-tmt": ["none", "fungicide", "other"],
    "germination": ["90-100%", "80-89%", "lt-80%"],
    "plant-growth": ["norm", "abnorm"],
    "leaves": ["norm", "abnorm"],
    "leafspots-halo": ["absent", "yellow-halos", "no-yellow-halos"],
    "leafspots-marg": ["w-s-marg", "no-w-s-marg", "dna"],
    "leafspot-size": ["lt-1/8", "gt-1/8", "dna"],
    "leaf-shread": ["absent", "present"],
    "leaf-malf": ["absent", "present"],
    "leaf-mild": ["absent", "upper-surf", "lower-surf"],
    "stem": ["norm", "abnorm"],
    "lodging": ["yes", "no"],
    "stem-cankers": ["absent", "below-soil", "above-soil", "above-sec-nde"],
    "canker-lesion": ["dna", "brown", "dk-brown-blk", "tan"],
    "fruiting-bodies": ["absent", "present"],
    "external-decay": ["absent", "firm-and-dry", "watery"],
    "mycelium": ["absent", "present"],
    "int-discolor": ["none", "brown", "black"],
    "sclerotia": ["absent", "present"],
    "fruit-pods": ["norm", "diseased", "few-present", "dna"],
    "fruit-spots": ["absent", "colored", "brown-w/blk-specks", "distort", "dna"],
    "seed": ["norm", "abnorm"],
    "mold-growth": ["absent", "present"],
    "seed-discolor": ["absent", "present"],
    "seed-size": ["norm", "lt-norm"],
    "shriveling": ["absent", "present"],
    "roots": ["norm", "rotted", "galls-cysts"],
}
ATRIBUTOS = list(CODIGOS)
VALORES_VALIDOS = {a: v + ["?"] for a, v in CODIGOS.items()}  # "?" = desconocido

# UCI: "only the first 15 [classes] have been used in prior work"; las otras 4
# tienen muy pocos ejemplos (2-4-d-injury tiene 1 solo en entrenamiento).
CLASES_EXCLUIDAS = ["diaporthe-pod-&-stem-blight", "cyst-nematode",
                    "2-4-d-injury", "herbicide-injury",
                    "phytophthora-rot",
                    "phyllosticta-leaf-spot"]

NOMBRE_ES = {
    "diaporthe-stem-canker": "cancro del tallo (Diaporthe)",
    "charcoal-rot": "podredumbre carbonosa",
    "rhizoctonia-root-rot": "podredumbre de raíz por Rhizoctonia",
    #"phytophthora-rot": "podredumbre por Phytophthora",
    "brown-stem-rot": "podredumbre marrón del tallo",
    "powdery-mildew": "oídio",
    "downy-mildew": "mildiu",
    "brown-spot": "mancha marrón (Septoria)",
    "bacterial-blight": "tizón bacteriano",
    "bacterial-pustule": "pústula bacteriana",
    "purple-seed-stain": "mancha púrpura de la semilla (Cercospora)",
    "anthracnose": "antracnosis",
    #"phyllosticta-leaf-spot": "mancha foliar por Phyllosticta",
    "alternarialeaf-spot": "mancha foliar por Alternaria",
    "frog-eye-leaf-spot": "mancha ojo de rana",
}


# Traducciones para mostrar los síntomas en los gráficos.
ATRIBUTO_ES = {
    "date": "Mes", "plant-stand": "Densidad de plantas", "precip": "Lluvias",
    "temp": "Temperatura", "hail": "Granizo", "crop-hist": "Historia del lote",
    "area-damaged": "Zona dañada del lote", "severity": "Severidad",
    "seed-tmt": "Tratamiento de semilla", "germination": "Germinación",
    "plant-growth": "Crecimiento", "leaves": "Hojas", "leafspots-halo": "Halo de las manchas",
    "leafspots-marg": "Margen de las manchas", "leafspot-size": "Tamaño de las manchas",
    "leaf-shread": "Hojas desgarradas", "leaf-malf": "Hojas deformadas",
    "leaf-mild": "Moho en hojas", "stem": "Tallo", "lodging": "Vuelco",
    "stem-cankers": "Cancros en el tallo", "canker-lesion": "Color del cancro",
    "fruiting-bodies": "Cuerpos fructíferos", "external-decay": "Pudrición externa del tallo",
    "mycelium": "Micelio", "int-discolor": "Decoloración interna", "sclerotia": "Esclerocios",
    "fruit-pods": "Vainas", "fruit-spots": "Manchas en vainas", "seed": "Semillas",
    "mold-growth": "Moho en semillas", "seed-discolor": "Decoloración de semillas",
    "seed-size": "Tamaño de semillas", "shriveling": "Semillas arrugadas", "roots": "Raíces",
}
VALOR_ES = {
    "april": "abril", "may": "mayo", "june": "junio", "july": "julio", "august": "agosto",
    "september": "septiembre", "october": "octubre", "normal": "normal", "norm": "normal",
    "lt-normal": "menor a lo normal", "lt-norm": "menor a lo normal",
    "gt-norm": "mayor a lo normal", "yes": "sí", "no": "no", "abnorm": "anormal",
    "diff-lst-year": "otro cultivo el año anterior", "same-lst-yr": "soja el año anterior",
    "same-lst-two-yrs": "soja los 2 años anteriores",
    "same-lst-sev-yrs": "soja varios años seguidos", "scattered": "dispersa",
    "low-areas": "zonas bajas", "upper-areas": "zonas altas", "whole-field": "todo el lote",
    "minor": "leve", "pot-severe": "potencialmente severa", "severe": "severa",
    "none": "ninguno", "fungicide": "fungicida", "other": "otro", "90-100%": "90-100 %",
    "80-89%": "80-89 %", "lt-80%": "menor al 80 %", "absent": "ausente", "present": "presente",
    "yellow-halos": "con halo amarillo", "no-yellow-halos": "sin halo amarillo",
    "w-s-marg": "con margen acuoso", "no-w-s-marg": "sin margen acuoso", "dna": "no aplica",
    "lt-1/8": "menor a 3 mm", "gt-1/8": "mayor a 3 mm", "upper-surf": "en la cara superior",
    "lower-surf": "en la cara inferior", "below-soil": "bajo el suelo",
    "above-soil": "sobre el suelo", "above-sec-nde": "sobre el segundo nudo",
    "brown": "marrón", "dk-brown-blk": "marrón oscuro a negro", "tan": "castaño claro",
    "firm-and-dry": "firme y seca", "watery": "acuosa", "black": "negra",
    "diseased": "enfermas", "few-present": "pocas", "colored": "coloreadas",
    "brown-w/blk-specks": "marrones con puntos negros", "distort": "deformadas",
    "rotted": "podridas", "galls-cysts": "con agallas o quistes", "?": "desconocido",
}


def describir(atributo, valor):
    """Ej.: describir("fruit-pods", "diseased") -> "Vainas: enfermas"."""
    return f"{ATRIBUTO_ES[atributo]}: {VALOR_ES.get(valor, valor)}"


def _leer(nombre_archivo):
    df = pd.read_csv(CARPETA_DATOS / nombre_archivo, header=None, dtype=str,
                     names=["clase"] + ATRIBUTOS)
    for atributo, etiquetas in CODIGOS.items():
        df[atributo] = df[atributo].map(lambda v: "?" if v == "?" else etiquetas[int(v)])
    return df[~df["clase"].isin(CLASES_EXCLUIDAS)]


def cargar_datos():
    """Devuelve (X_ent, y_ent), (X_prueba, y_prueba) con la división oficial de UCI.

    Se quitan las plantas repetidas, y también las plantas de prueba que son
    idénticas a una de entrenamiento: si no, el modelo se evaluaría con
    casos que ya vio.
    """
    ent, prueba = _leer("soybean-large.data"), _leer("soybean-large.test")
    n_ent, n_prueba = len(ent), len(prueba)

    ent = ent.drop_duplicates()
    prueba = prueba.drop_duplicates()
    vistas = set(map(tuple, ent.values))
    prueba = prueba[[tuple(fila) not in vistas for fila in prueba.values]]

    print(f"Entrenamiento: {n_ent} plantas (15 clases) -> {len(ent)} sin repetidas")
    print(f"Prueba:        {n_prueba} plantas (15 clases) -> {len(prueba)} sin repetidas "
          f"ni iguales a una de entrenamiento")
    return ((ent[ATRIBUTOS].reset_index(drop=True), ent["clase"].reset_index(drop=True)),
            (prueba[ATRIBUTOS].reset_index(drop=True), prueba["clase"].reset_index(drop=True)))
