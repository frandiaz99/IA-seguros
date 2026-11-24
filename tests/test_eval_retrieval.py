from __future__ import annotations

from pathlib import Path

import pytest

from knowledge.chunking import chunk_file
from knowledge.embeddings import FakeEmbedder
from knowledge.ingest import load_path
from knowledge.store import open_store
from scripts import eval_retrieval as ev

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
F = "condiciones/fedpat_automotores_2025.pdf"


def test_clave_uses_codigo_when_present():
    assert ev.clave({"fuente": F, "codigo": "CG-RH 2.1"}) == f"{F}#CG-RH 2.1"
    assert ev.clave({"fuente": "normativa/ley.md"}) == "normativa/ley.md"


def test_esperadas_ignores_policy_sources():
    caso = {"fuentes_esperadas": [f"{F}#CG-CO 16.1", "polizas#1006"]}
    assert ev.esperadas(caso) == [f"{F}#CG-CO 16.1"]
    assert ev.esperadas({"fuentes_esperadas": []}) == []


def test_hit_counts_any_expected_clause():
    recuperadas = ["a#1", "a#2", "a#3"]
    assert ev.hit_at_k(recuperadas, ["a#9", "a#2"], k=2)
    assert not ev.hit_at_k(recuperadas, ["a#3"], k=2)
    assert ev.posicion(recuperadas, ["a#3", "a#2"]) == 2
    assert ev.posicion(recuperadas, ["a#9"]) is None


def test_mode_names_become_retriever_options(tmp_path):
    store = open_store(FakeEmbedder(), path=str(tmp_path / "chroma"))
    store.index_document(
        load_path(DOCS / "condiciones" / "fedpat_automotores_2025.pdf", DOCS)[0], []
    )
    r = ev.make_retriever(store, "vector")
    assert r.modo == "vector" and not r.con_rerank and not r.con_reescritura
    assert ev.usa_llm("hibrida+rerank") and not ev.usa_llm("hibrida")
    with pytest.raises(ValueError):
        ev.make_retriever(store, "hibrida+rerank")  # rerank sin LLMClient


def test_end_to_end_with_fake_embedder(tmp_path, capsys):
    """Indexa el PDF real con el embedder falso (sin red) y corre el script completo."""
    store_path = str(tmp_path / "chroma")
    docs = load_path(DOCS / "condiciones" / "fedpat_automotores_2025.pdf", DOCS)
    open_store(FakeEmbedder(), path=store_path).index_document(docs[0], chunk_file(docs))
    code = ev.main(["--embedder", "fake", "--store", store_path, "--modos", "bm25", "--k", "5"])
    salida = capsys.readouterr().out
    assert code == 0
    assert "hit@k por cláusula" in salida and "bm25" in salida
    assert "Fuera de alcance" in salida


def test_numero_de_poliza_from_question():
    assert ev.numero_de_poliza("Tengo la póliza 1002 y el granizo...") == "1002"
    assert ev.numero_de_poliza("Póliza 1003: una piedra en la ruta") == "1003"
    assert ev.numero_de_poliza("¿Cuánto tiempo tengo para denunciar?") is None


def test_filtro_para_uses_the_policy_plan(polizas_db):
    from knowledge.lexical import matches

    w = ev.filtro_para("Póliza 1001: le rompí el paragolpes a otro auto", polizas_db)
    assert matches({"familia": "CG-RC", "codigo": "CG-RC 1.1"}, w)
    assert not matches({"familia": "CG-RH", "codigo": "CG-RH 2.1"}, w)
    assert ev.filtro_para("Póliza 9999: no existe", polizas_db) is None
    assert ev.filtro_para("Sin número de póliza", polizas_db) is None
    assert ev.usa_plan("vector+plan") and not ev.usa_plan("vector")


def test_acierto_counts_out_of_plan_extras_and_celda_shows_them():
    assert ev.acierto(["a#1"], ["a#9"], ["a#9"], k=1)
    assert not ev.acierto(["a#1"], [], ["a#9"], k=1)
    assert ev.celda(["a#1", "a#2"], [], ["a#2"]) == "2"
    assert ev.celda(["a#1"], ["a#9"], ["a#9"]) == "fuera"
    assert ev.celda(["a#1"], [], ["a#9"]) == "—"
    assert ev.usa_doble("vector+doble") and not ev.usa_doble("vector+plan")
