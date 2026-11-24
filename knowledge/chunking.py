"""Chunking: `Document` → `Chunk` con cuatro estrategias, elegidas por tipo de documento.

Adaptado del repo del curso: se agrega `chunk_por_clausula` para las condiciones de seguro.

Los tokens se estiman con `estimate_tokens` de la Clase 2 (`ceil(caracteres / 4)`): es una
estimación, pero es la misma que usa el `ContextManager`, así que los presupuestos cuadran.
Ningún chunk supera `max_tokens` y, para un mismo archivo, la salida es determinista.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from context.manager import estimate_tokens
from knowledge.ingest import PAGE_BREAK, Document

SEPARATORS = ("\n\n", "\n", ". ")
FIXED_OVERLAP_RATIO = 0.15  # 60 tokens de traslape con chunks de 400.
# Tamaño por defecto heredado del curso; hay que validarlo con el golden propio.
CHUNK_TOKENS = 400

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Código de cláusula de las condiciones uniformes de la SSN: "CG-RH 2.1", "SO-RC 6.1".
_CLAUSULA = re.compile(r"^((?:SO|CG|CA)-[A-Z]{2}) ?(\d+\.\d+)(?:\s+(.*))?$")
_FAMILIA = re.compile(r"^(?:SO|CG|CA)-[A-Z]{2}$")
_CODIGO_PARTIDO = re.compile(r"(?m)^((?:SO|CG|CA)-[A-Z]{2})\s*\n(\d+\.\d+)(?=[ \n]|$)")
_MINUSCULA = re.compile(r"[a-záéíóúüñ]")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # f"{doc_id}#{n}" con n desde 0
    texto: str
    metadatos: dict  # los del Document + doc_id, seccion?, n


def _chunks(doc: Document, pieces: list[tuple[str, str | None]], start: int = 0) -> list[Chunk]:
    chunks = []
    for offset, (texto, seccion) in enumerate(pieces):
        n = start + offset
        metadatos = {**doc.metadatos, "doc_id": doc.doc_id, "n": n}
        if seccion:
            metadatos["seccion"] = seccion
        chunks.append(Chunk(f"{doc.doc_id}#{n}", texto, metadatos))
    return chunks


def _split_tokens(texto: str, max_tokens: int) -> list[str]:
    """Último recurso: corta por palabras sin pasar de `max_tokens` (o por caracteres)."""
    pieces, current = [], ""
    for word in texto.split():
        while estimate_tokens(word) > max_tokens:  # Una "palabra" más larga que el límite.
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[: max_tokens * 4])
            word = word[max_tokens * 4 :]
        candidate = f"{current} {word}" if current else word
        if estimate_tokens(candidate) > max_tokens:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def split_recursivo(texto: str, max_tokens: int) -> list[str]:
    """Parte por `\\n\\n` → `\\n` → `. ` y, solo como último recurso, por tokens.

    Junta piezas vecinas mientras quepan en `max_tokens`, así que respeta párrafos y
    oraciones siempre que puede.
    """
    texto = texto.strip()
    if not texto:
        return []
    if estimate_tokens(texto) <= max_tokens:
        return [texto]
    for sep in SEPARATORS:
        if sep not in texto:
            continue
        parts = [p for p in texto.split(sep) if p.strip()]
        result, current = [], ""
        for part in parts:
            # Al partir por ". " el punto se queda con su oración.
            piece = part + "." if sep == ". " and not part.endswith(".") else part
            candidate = f"{current}{sep if sep != '. ' else ' '}{piece}" if current else piece
            if estimate_tokens(candidate) <= max_tokens:
                current = candidate
                continue
            if current:
                result.append(current.strip())
            if estimate_tokens(piece) <= max_tokens:
                current = piece
            else:
                result.extend(split_recursivo(piece, max_tokens))
                current = ""
        if current.strip():
            result.append(current.strip())
        return result
    return _split_tokens(texto, max_tokens)


def split_por_encabezados(texto: str) -> list[tuple[str, str]]:
    """Secciones de un Markdown: `[(ruta, cuerpo)]`.

    `ruta` son los encabezados vigentes unidos con " > ", sin `#`
    ("Escalamiento > Prioridad alta"). `cuerpo` empieza con su línea de encabezado.
    """
    sections: list[tuple[str, list[str]]] = []
    path: list[tuple[int, str]] = []
    for line in texto.splitlines():
        match = _HEADING.match(line)
        if match:
            level, title = len(match.group(1)), match.group(2)
            path = [(lvl, t) for lvl, t in path if lvl < level] + [(level, title)]
            sections.append((" > ".join(t for _, t in path), [line]))
        elif sections:
            sections[-1][1].append(line)
        else:
            sections.append(("", [line]))
    return [
        (ruta, "\n".join(lines).strip()) for ruta, lines in sections if "\n".join(lines).strip()
    ]


def chunk_fixed(doc: Document, max_tokens: int = 400, overlap: int = 60) -> list[Chunk]:
    """Ventanas de `max_tokens` con `overlap` tokens de traslape. No mira la estructura."""
    words = doc.texto.split()
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = start
        while end < len(words) and estimate_tokens(" ".join(words[start : end + 1])) <= max_tokens:
            end += 1
        if end == start:  # Una palabra más larga que el límite.
            pieces.extend(_split_tokens(words[start], max_tokens))
            start += 1
            continue
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        back = end
        while back > start + 1 and estimate_tokens(" ".join(words[back - 1 : end])) <= overlap:
            back -= 1
        start = back if back < end else end
    return _chunks(doc, [(p, None) for p in pieces])


def chunk_recursive(doc: Document, max_tokens: int = 400) -> list[Chunk]:
    """Respeta párrafos y oraciones: `split_recursivo` sobre el texto completo."""
    return _chunks(doc, [(p, None) for p in split_recursivo(doc.texto, max_tokens)])


def _markdown_pieces(doc: Document, max_tokens: int) -> list[tuple[str, str | None]]:
    pieces: list[tuple[str, str | None]] = []
    for ruta, cuerpo in split_por_encabezados(doc.texto):
        heading, _, body = cuerpo.partition("\n")
        if not _HEADING.match(heading):
            heading, body = "", cuerpo
        if not body.strip():
            continue  # Encabezado sin texto propio: su contenido está en las subsecciones.
        if estimate_tokens(cuerpo) <= max_tokens:
            pieces.append((cuerpo, ruta or None))
            continue
        # Sección larga: se parte y cada pedazo conserva su encabezado al inicio.
        budget = max_tokens - estimate_tokens(heading + "\n") if heading else max_tokens
        for part in split_recursivo(body, budget):
            pieces.append((f"{heading}\n{part}" if heading else part, ruta or None))
    return pieces


def chunk_markdown(doc: Document, max_tokens: int = 400) -> list[Chunk]:
    """Un chunk por sección; `seccion` = ruta de encabezados (S23)."""
    return _chunks(doc, _markdown_pieces(doc, max_tokens))


@dataclass
class Clausula:
    codigo: str  # "CG-RH 2.1"
    titulo: str  # "EXCLUSIONES A LA COBERTURA PARA ROBO O HURTO"
    pagina: int  # página del PDF donde empieza (desde 1)
    lineas: list[str]

    @property
    def familia(self) -> str:
        return self.codigo.split()[0]

    @property
    def cuerpo(self) -> str:
        return "\n".join(self.lineas).strip()


def _sin_minusculas(texto: str) -> bool:
    return not _MINUSCULA.search(texto)


def split_por_clausulas(texto: str) -> list[Clausula]:
    """Cláusulas de un PDF de condiciones, en el orden del documento.

    Un encabezado es una línea con el código solo ("CG-RH 1.1") o con un título en
    mayúsculas ("CG-RH 1.1 RIESGO CUBIERTO"). Si el código va solo, el título son las
    líneas en mayúsculas que siguen. Así se descartan dos falsos encabezados: las
    remisiones dentro del texto ("CG-RC 2.1 Exclusiones a la cobertura...") y el índice
    ("CA-RC 3.2 Carga Notoriamente... 18"), que tienen minúsculas. El texto anterior a la
    primera cláusula (portada e índice) se descarta.

    Si un código aparece más de una vez (por ejemplo, en una página de resumen), se
    queda la aparición con más texto.
    """
    # El extractor a veces corta el código en dos líneas: "CG-RC\n1.1 RIESGO CUBIERTO".
    texto = _CODIGO_PARTIDO.sub(r"\1 \2", texto)
    clausulas: list[Clausula] = []
    esperando_titulo = False
    for pagina, contenido in enumerate(texto.split(PAGE_BREAK), start=1):
        for linea in contenido.splitlines():
            linea = linea.strip()
            match = _CLAUSULA.match(linea)
            if match and _sin_minusculas(match.group(3) or ""):
                codigo = f"{match.group(1)} {match.group(2)}"
                clausulas.append(Clausula(codigo, (match.group(3) or "").strip(), pagina, []))
                esperando_titulo = not clausulas[-1].titulo
                continue
            if _FAMILIA.match(linea):  # "CG-RH" solo: encabezado de familia, no es contenido.
                continue
            if not clausulas:
                continue
            actual = clausulas[-1]
            if esperando_titulo and linea and _sin_minusculas(linea):
                actual.titulo = f"{actual.titulo} {linea}".strip()
                continue
            esperando_titulo = False
            actual.lineas.append(linea)

    mejor: dict[str, Clausula] = {}
    for clausula in clausulas:
        previa = mejor.get(clausula.codigo)
        if previa is None or len(clausula.cuerpo) > len(previa.cuerpo):
            mejor[clausula.codigo] = clausula
    elegidas = {id(c) for c in mejor.values()}
    return [c for c in clausulas if id(c) in elegidas and c.cuerpo]


def chunk_por_clausula(doc: Document, max_tokens: int = CHUNK_TOKENS) -> list[Chunk]:
    """Un chunk por cláusula; si no entra en `max_tokens`, se parte con `split_recursivo`
    y cada pedazo conserva el encabezado. Metadatos: `codigo`, `familia`, `seccion`
    (el título) y `pagina`."""
    chunks: list[Chunk] = []
    for clausula in split_por_clausulas(doc.texto):
        encabezado = f"{clausula.codigo} {clausula.titulo}".strip()
        completo = f"{encabezado}\n{clausula.cuerpo}"
        if estimate_tokens(completo) <= max_tokens:
            partes = [completo]
        else:
            budget = max_tokens - estimate_tokens(encabezado + "\n")
            partes = [f"{encabezado}\n{p}" for p in split_recursivo(clausula.cuerpo, budget)]
        for parte in partes:
            n = len(chunks)
            metadatos = {
                **doc.metadatos,
                "doc_id": doc.doc_id,
                "n": n,
                "codigo": clausula.codigo,
                "familia": clausula.familia,
                "seccion": clausula.titulo or clausula.codigo,
                "pagina": clausula.pagina,
            }
            chunks.append(Chunk(f"{doc.doc_id}#{n}", parte, metadatos))
    return chunks


def chunk_document(doc: Document, max_tokens: int = CHUNK_TOKENS) -> list[Chunk]:
    """Elige la estrategia por `tipo_doc`: condicion → por cláusula; normativa →
    recursiva; el resto → fija (con 15% de traslape)."""
    tipo = doc.metadatos.get("tipo_doc")
    if tipo == "condicion":
        return chunk_por_clausula(doc, max_tokens)
    if tipo == "normativa":
        return chunk_recursive(doc, max_tokens)
    return chunk_fixed(doc, max_tokens, overlap=round(max_tokens * FIXED_OVERLAP_RATIO))


def chunk_file(docs: list[Document], max_tokens: int = CHUNK_TOKENS) -> list[Chunk]:
    """Chunks de todos los `Document` de un archivo (las páginas de un PDF), con `n`
    continuo entre páginas para que `chunk_id` sea único por archivo."""
    chunks: list[Chunk] = []
    for doc in docs:
        for chunk in chunk_document(doc, max_tokens):
            n = len(chunks)
            chunks.append(Chunk(f"{doc.doc_id}#{n}", chunk.texto, {**chunk.metadatos, "n": n}))
    return chunks
