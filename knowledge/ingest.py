"""Ingesta: archivos de data/docs → `Document` con texto limpio y metadatos.

Adaptado del repo del curso (Agente Operador). Un `Document` por archivo (Markdown y TXT).
Los PDF de condiciones (`data/docs/condiciones/`) son un solo `Document` que conserva los
saltos de página (`\\f`). Hay dos motivos: las cláusulas cruzan de página y
`chunk_por_clausula` necesita el texto completo, y con los saltos se calcula en qué página
empieza cada cláusula. Los demás PDF siguen siendo un `Document` por página.

El `doc_id` es la ruta relativa a la raíz del corpus, siempre con "/": es estable entre
ejecuciones y sistemas y es la llave para borrar y reindexar un archivo completo.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pymupdf

PAGE_BREAK = "\f"  # Separador de páginas dentro del texto completo de un PDF.
REPEATED_LINE_RATIO = 0.6  # Una línea en ≥ 60% de las páginas es encabezado o pie.
EDGE_LINES = 2  # Líneas del borde de cada página donde se buscan "Página N de M".

_HYPHENATED = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_DIGITS = re.compile(r"\d+")
# El extractor puede separar la primera letra de cada inciso: "1)\n C\nuando" → "1) Cuando".
_LIST_MARKER = re.compile(r"(\d+\))\n ?([A-ZÁÉÍÓÚÑ])\n(?=[a-záéíóúñ])")

# Datos de cada documento de condiciones, por nombre de archivo (sin extensión).
CONDICIONES: dict[str, dict[str, str]] = {
    "fedpat_automotores_2025": {
        "compania": "Federación Patronal",
        "version": "2025",
        "url": "https://www.fedpat.com.ar/wp-content/uploads/2025/08/Condiciones-Automotores-2025.pdf",
    },
}
# Carpeta del corpus → `tipo_doc`.
TIPOS: dict[str, str] = {"condiciones": "condicion", "normativa": "normativa"}


@dataclass(frozen=True)
class Document:
    doc_id: str  # ruta relativa a data/docs, con "/" (estable entre ejecuciones y sistemas)
    texto: str
    metadatos: dict  # fuente, tipo_doc, titulo, pagina?, proveedor?, hash


class IngestError(Exception):
    """El archivo no se puede ingerir: formato no soportado, PDF ilegible, etc."""


def orden_de_lectura(
    bloques: list[tuple[float, float, float, float, str]], ancho: float, alto: float
) -> list[str]:
    """Ordena bloques `(x0, y0, x1, y1, texto)` como se lee una página a dos columnas.

    El orden en que el PDF guarda el texto no siempre es el de lectura: en las páginas 20
    y 21 de las condiciones, la columna derecha viene antes que la izquierda, y la mitad
    de CG-CO 16.1 quedaba asignada a CG-CO 14.1. Con dos columnas se lee: encabezado de
    ancho completo, columna izquierda de arriba abajo, columna derecha, pie. En una página
    a una columna, de arriba abajo.
    """
    medio = ancho / 2
    dos_columnas = any(x0 >= medio for x0, _, _, _, _ in bloques)

    def clave(bloque: tuple[float, float, float, float, str]) -> tuple:
        x0, y0, x1, _, _ = bloque
        if not dos_columnas:
            return (0, y0, x0)
        if x0 < medio < x1:  # Cruza el centro: encabezado o pie de página.
            return (0 if y0 < alto / 2 else 3, y0, x0)
        return (1 if x0 < medio else 2, y0, x0)

    return [texto for *_, texto in sorted(bloques, key=clave)]


def texto_por_columnas(page: pymupdf.Page) -> str:
    """Texto de una página de PyMuPDF en orden de lectura (ver `orden_de_lectura`)."""
    bloques = [
        (b[0], b[1], b[2], b[3], b[4]) for b in page.get_text("blocks") if b[6] == 0
    ]  # b[6] == 0: bloque de texto (no imagen)
    return "\n".join(
        t.strip("\n") for t in orden_de_lectura(bloques, page.rect.width, page.rect.height)
    )


def fix_pdf_artifacts(texto: str) -> str:
    """Arregla un corte que dejan los extractores de PDF: la letra inicial suelta de cada inciso."""
    return _LIST_MARKER.sub(r"\1 \2", texto)


def clean_text(texto: str) -> str:
    """Limpia el texto de un archivo completo con tres reglas, en este orden.

    1. Une palabras partidas con guion al final de línea ("res-\\npuesta" → "respuesta").
    2. Quita las líneas que se repiten idénticas en ≥ 60% de las páginas (encabezados y
       pies). Las páginas van separadas por `\\f`. En las dos primeras y dos últimas
       líneas de cada página los números no cuentan, para que "Página 1 de 4" y
       "Página 2 de 4" sean la misma línea. Con una sola página no quita nada.
    3. Colapsa espacios y saltos de línea múltiples.

    Normaliza a Unicode NFC antes de todo.
    """
    texto = unicodedata.normalize("NFC", texto)
    texto = _HYPHENATED.sub(r"\1\2", texto)

    pages = texto.split(PAGE_BREAK)
    if len(pages) > 1:
        threshold = REPEATED_LINE_RATIO * len(pages)
        exact = Counter(
            line for page in pages for line in {_line_key(x) for x in page.splitlines()}
        )
        repeated = {line for line, n in exact.items() if line and n >= threshold}
        # "Página 1 de 4" y "Página 2 de 4" solo difieren en números: se comparan sin ellos,
        # pero solo en los bordes de la página, donde viven encabezados y pies.
        edges = Counter(
            key for page in pages for key in {_DIGITS.sub("#", x) for x in _edge_lines(page)}
        )
        numbered = {key for key, n in edges.items() if key and n >= threshold}
        pages = [
            "\n".join(
                line
                for index, line in enumerate(page.splitlines())
                if _line_key(line) not in repeated
                and not (_is_edge(page, index) and _DIGITS.sub("#", _line_key(line)) in numbered)
            )
            for page in pages
        ]

    cleaned = []
    for page in pages:
        lines = [_SPACES.sub(" ", line).strip() for line in page.splitlines()]
        cleaned.append(_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip())
    return PAGE_BREAK.join(cleaned)


def _line_key(line: str) -> str:
    return _SPACES.sub(" ", line).strip()


def _edge_lines(page: str) -> list[str]:
    lines = page.splitlines()
    return [_line_key(line) for index, line in enumerate(lines) if _is_edge(page, index)]


def _is_edge(page: str, index: int) -> bool:
    """Las dos primeras y las dos últimas líneas de la página."""
    total = len(page.splitlines())
    return index < EDGE_LINES or index >= total - EDGE_LINES


def _hash(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _tipo_doc(doc_id: str) -> str:
    """Tipo según la carpeta: condiciones → condicion, normativa → normativa."""
    carpeta = doc_id.split("/", 1)[0] if "/" in doc_id else ""
    return TIPOS.get(carpeta, "documento")


def _readable_name(path: Path) -> str:
    return path.stem.replace("-", " ").replace("_", " ").capitalize()


def _metadatos(doc_id: str, path: Path, texto: str, titulo: str) -> dict:
    metadatos = {
        "fuente": doc_id,
        "tipo_doc": _tipo_doc(doc_id),
        "titulo": titulo,
        "hash": _hash(texto),
    }
    if metadatos["tipo_doc"] == "condicion":
        info = CONDICIONES.get(path.stem, {})
        metadatos["compania"] = info.get("compania", "desconocida")
        metadatos["version"] = info.get("version", "desconocida")
    return metadatos


def load_markdown(path: Path, doc_id: str) -> list[Document]:
    texto = clean_text(path.read_text(encoding="utf-8"))
    titulo = next(
        (line[2:].strip() for line in texto.splitlines() if line.startswith("# ")),
        _readable_name(path),
    )
    return [Document(doc_id, texto, _metadatos(doc_id, path, texto, titulo))]


def load_text(path: Path, doc_id: str) -> list[Document]:
    texto = clean_text(path.read_text(encoding="utf-8"))
    return [Document(doc_id, texto, _metadatos(doc_id, path, texto, _readable_name(path)))]


def load_pdf(path: Path, doc_id: str) -> list[Document]:
    """Condiciones: un solo `Document` que conserva los `\\f` entre páginas.

    Otros PDF: un `Document` por página (`pagina` desde 1); todas comparten `doc_id` y `hash`.
    """
    try:
        with pymupdf.open(path) as pdf:
            raw = PAGE_BREAK.join(texto_por_columnas(page) for page in pdf)
    except Exception as e:
        raise IngestError(f"no se pudo leer el PDF {doc_id}: {e}") from e
    texto = clean_text(fix_pdf_artifacts(raw))
    titulo = _readable_name(path)
    if _tipo_doc(doc_id) == "condicion":
        info = CONDICIONES.get(path.stem, {})
        titulo = (
            f"Condiciones de seguro automotor {info.get('compania', '')} {info.get('version', '')}"
        )
        return [Document(doc_id, texto, _metadatos(doc_id, path, texto, titulo.strip()))]
    base = _metadatos(doc_id, path, texto.replace(PAGE_BREAK, "\n\n"), titulo)
    return [
        Document(doc_id, page, {**base, "pagina": number})
        for number, page in enumerate(texto.split(PAGE_BREAK), start=1)
        if page.strip()
    ]


LOADERS: dict[str, Callable[[Path, str], list[Document]]] = {
    ".md": load_markdown,
    ".txt": load_text,
    ".pdf": load_pdf,
}


def load_path(path: Path, root: Path) -> list[Document]:
    """Carga un archivo; `doc_id` es su ruta relativa a `root` con "/"."""
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise IngestError(f"formato no soportado: {path.suffix.lower() or path.name}")
    doc_id = path.relative_to(root).as_posix()
    return loader(path, doc_id)


def corpus_files(root: Path) -> list[Path]:
    """Archivos del corpus en orden estable (ordenados por ruta)."""
    return sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))


def load_dir(root: Path) -> list[Document]:
    """Todos los documentos de `root`, recorridos en orden estable."""
    return [doc for path in corpus_files(root) for doc in load_path(path, root)]
