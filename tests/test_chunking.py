from __future__ import annotations

import json
from pathlib import Path

import pytest

from context.manager import estimate_tokens
from knowledge.chunking import (
    CHUNK_TOKENS,
    chunk_document,
    chunk_file,
    chunk_por_clausula,
    split_por_clausulas,
    split_por_encabezados,
    split_recursivo,
)
from knowledge.ingest import PAGE_BREAK, Document, load_path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
PDF = DOCS / "condiciones" / "fedpat_automotores_2025.pdf"
GOLDEN = ROOT / "data" / "golden" / "golden_v1.jsonl"

# Texto sintético con las trampas del PDF real: índice, remisiones en minúsculas,
# código partido en dos líneas, encabezado de familia y saltos de página.
SINTETICO = PAGE_BREAK.join(
    [
        "ÍNDICE\nCG-RH 1.1 Riesgo Cubierto 11\nCG-RH 2.1 Exclusiones 11",
        "CG-RH\nROBO O HURTO\nCG-RH 1.1\nRIESGO CUBIERTO\nEl Asegurador indemnizará el robo.\n"
        "CG-RH 2.1 EXCLUSIONES A LA COBERTURA PARA ROBO O HURTO\nNo indemnizará:\n"
        "1) Fuera del país.",
        "2) Equipos de sonido. Ver la Cláusula\nCG-RH 1.1 Riesgo Cubierto, de las condiciones.\n"
        "CG-RC\n1.1 RIESGO CUBIERTO\nEl Asegurador mantendrá indemne al Asegurado.",
    ]
)


def _doc(texto: str = SINTETICO) -> Document:
    metadatos = {"fuente": "condiciones/x.pdf", "tipo_doc": "condicion", "hash": "h"}
    return Document("condiciones/x.pdf", texto, metadatos)


@pytest.fixture(scope="module")
def condiciones() -> Document:
    return load_path(PDF, DOCS)[0]


def test_split_por_encabezados_builds_heading_path():
    texto = "# Guía\nIntro\n## Uno\nA\n### Uno punto uno\nB\n## Dos\nC"
    assert split_por_encabezados(texto) == [
        ("Guía", "# Guía\nIntro"),
        ("Guía > Uno", "## Uno\nA"),
        ("Guía > Uno > Uno punto uno", "### Uno punto uno\nB"),
        ("Guía > Dos", "## Dos\nC"),
    ]


def test_split_recursivo_prefers_paragraphs():
    texto = "Primer párrafo corto.\n\nSegundo párrafo corto."
    assert split_recursivo(texto, max_tokens=8) == [
        "Primer párrafo corto.",
        "Segundo párrafo corto.",
    ]


def test_clausulas_skip_index_and_cross_references():
    clausulas = split_por_clausulas(_doc().texto)
    assert [c.codigo for c in clausulas] == ["CG-RH 1.1", "CG-RH 2.1", "CG-RC 1.1"]
    rh11, rh21, rc11 = clausulas
    assert rh11.titulo == "RIESGO CUBIERTO"
    assert rh21.titulo == "EXCLUSIONES A LA COBERTURA PARA ROBO O HURTO"
    # La remisión "CG-RH 1.1 Riesgo Cubierto, de las..." queda dentro de CG-RH 2.1.
    assert "Ver la Cláusula" in rh21.cuerpo and "CG-RH 1.1 Riesgo Cubierto" in rh21.cuerpo


def test_clausulas_join_split_code_and_track_page():
    clausulas = {c.codigo: c for c in split_por_clausulas(_doc().texto)}
    assert clausulas["CG-RC 1.1"].titulo == "RIESGO CUBIERTO"
    assert clausulas["CG-RH 1.1"].pagina == 2
    assert clausulas["CG-RC 1.1"].pagina == 3
    assert clausulas["CG-RH 1.1"].familia == "CG-RH"


def test_family_header_is_not_content():
    clausulas = {c.codigo: c for c in split_por_clausulas(_doc().texto)}
    assert "CG-RC" not in clausulas["CG-RH 2.1"].cuerpo.splitlines()


def test_long_clause_is_split_and_keeps_its_heading():
    cuerpo = "\n".join(f"{i}) Inciso número {i} con algo de texto." for i in range(1, 60))
    chunks = chunk_por_clausula(_doc(f"CG-DA 2.1 EXCLUSIONES\n{cuerpo}"), max_tokens=60)
    assert len(chunks) > 1
    assert all(c.texto.startswith("CG-DA 2.1 EXCLUSIONES\n") for c in chunks)
    assert all(estimate_tokens(c.texto) <= 60 for c in chunks)
    assert {c.metadatos["codigo"] for c in chunks} == {"CG-DA 2.1"}


def test_chunk_document_uses_clauses_for_condiciones():
    chunks = chunk_document(_doc())
    assert [c.metadatos["codigo"] for c in chunks] == ["CG-RH 1.1", "CG-RH 2.1", "CG-RC 1.1"]
    assert chunks[0].metadatos["seccion"] == "RIESGO CUBIERTO"
    assert chunks[0].chunk_id == "condiciones/x.pdf#0"


def test_real_pdf_has_every_clause_the_golden_cites(condiciones):
    codigos = {c.metadatos["codigo"] for c in chunk_file([condiciones])}
    citadas = {
        fuente.split("#", 1)[1]
        for linea in GOLDEN.read_text(encoding="utf-8").splitlines()
        for fuente in json.loads(linea)["fuentes_esperadas"]
        if fuente.startswith("condiciones/")
    }
    assert citadas <= codigos


def test_real_pdf_pages_and_sizes(condiciones):
    chunks = chunk_file([condiciones])
    por_codigo = {c.metadatos["codigo"]: c for c in chunks}
    assert por_codigo["CG-RC 1.1"].metadatos["pagina"] == 9
    assert por_codigo["CA-RC 6.1"].metadatos["seccion"].startswith("VEHÍCULOS PROPULSADOS POR GAS")
    assert all(estimate_tokens(c.texto) <= CHUNK_TOKENS for c in chunks)
    assert chunk_file([condiciones]) == chunks  # determinista


def test_orden_de_lectura_reads_left_column_before_right():
    from knowledge.ingest import orden_de_lectura

    # Como en la página 21: el PDF guarda primero la columna derecha.
    bloques = [
        (312, 84, 528, 100, "derecha arriba"),
        (312, 300, 528, 320, "derecha abajo"),
        (85, 84, 301, 100, "izquierda arriba"),
        (85, 600, 301, 620, "izquierda abajo"),
        (85, 740, 567, 760, "pie de página"),
    ]
    assert orden_de_lectura(bloques, ancho=612, alto=792) == [
        "izquierda arriba",
        "izquierda abajo",
        "derecha arriba",
        "derecha abajo",
        "pie de página",
    ]


def test_orden_de_lectura_single_column_is_top_to_bottom():
    from knowledge.ingest import orden_de_lectura

    bloques = [(85, 300, 567, 320, "segundo"), (85, 84, 567, 100, "primero")]
    assert orden_de_lectura(bloques, ancho=612, alto=792) == ["primero", "segundo"]


def test_real_pdf_claim_deadline_is_in_cg_co_16_1(condiciones):
    """Regresión: con pypdf, esta parte de CG-CO 16.1 quedaba asignada a CG-CO 14.1."""
    clausulas = {c.codigo: c for c in split_por_clausulas(condiciones.texto)}
    assert "bajo pena de caducidad" in clausulas["CG-CO 16.1"].cuerpo.replace("\n", " ")
    assert "CAMBIO DE TITULAR" in clausulas["CG-CO 16.1"].cuerpo
    assert "CAMBIO DE TITULAR" not in clausulas["CG-CO 14.1"].cuerpo
