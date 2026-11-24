"""Búsqueda doble para una póliza: lo que le aplica y lo que su plan no incluye.

    hits = buscar_en_poliza(retriever, pregunta, poliza, k=5, extra=2)

1. Búsqueda **con** el filtro del plan: las `k` cláusulas que le aplican al asegurado
   (`metadatos["en_plan"] = True`).
2. Búsqueda **sin** filtro: hasta `extra` cláusulas relevantes que el plan **no** incluye
   (`en_plan = False`), al final de la lista.

¿Por qué dos búsquedas? Con el filtro solo, la póliza 1002 (terceros completo sin
granizo) nunca ve la cláusula `CA-DA 1.1`, y el agente no puede explicar **por qué** el
granizo no está cubierto. Sin filtro, podría citar una cláusula que el plan no tiene y
prometer una cobertura inexistente. Con las dos, y la marca, el LLM puede responder "no
está cubierto: hace falta la cláusula CA-DA 1.1 y tu póliza no la tiene".
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from knowledge.lexical import matches
from polizas.db import filtro_clausulas

if TYPE_CHECKING:
    from knowledge.retrieval import Retriever
    from knowledge.store import Hit

EXTRA = 2  # Cuántas cláusulas fuera del plan se agregan como máximo.


def _marcar(hit: Hit, en_plan: bool) -> Hit:
    return replace(hit, metadatos={**hit.metadatos, "en_plan": en_plan})


def buscar_en_poliza(
    retriever: Retriever, pregunta: str, poliza: dict, k: int = 5, extra: int = EXTRA
) -> list[Hit]:
    """Las `k` cláusulas del plan y, al final, hasta `extra` relevantes que no incluye."""
    filtro = filtro_clausulas(poliza)
    del_plan = [_marcar(h, True) for h in retriever.search(pregunta, k=k, where=filtro)]
    if extra <= 0:
        return del_plan
    vistos = {h.chunk_id for h in del_plan}
    fuera = [
        _marcar(h, False)
        for h in retriever.search(pregunta, k=k, where=None)
        if h.chunk_id not in vistos and not matches(h.metadatos, filtro)
    ]
    return del_plan + fuera[:extra]
