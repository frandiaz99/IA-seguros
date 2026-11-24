"""Retrieval híbrido: vectores y BM25 fusionados con RRF, más reescritura y re-ranking.

    pregunta → [reescritura] → por consulta: top-N vectorial y top-N BM25 → RRF → [rerank] → top-k

Copiado del repo del curso (Clase 7) sin el modo grafo de la Clase 8. GraphRAG queda como
opcional del proyecto: las cláusulas se remiten entre sí (por ejemplo, GNC: exclusión en
CG-DA 2.1 → cláusula adicional CA-RC 6.1).

`Retriever.search` tiene la misma firma que `VectorStore.search`, así que `answer()` lo
usa sin cambios. `where` sirve para filtrar por los códigos del plan de la póliza.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Literal

from contracts.structured_output import StructuredOutputError
from core.errors import AllProvidersFailedError
from knowledge.lexical import BM25Index
from knowledge.rerank import rerank
from knowledge.rewrite import rewrite_query

if TYPE_CHECKING:
    from core.llm_client import LLMClient
    from knowledge.store import Hit, VectorStore

Modo = Literal["vector", "bm25", "hibrida"]
MODOS: tuple[Modo, ...] = ("vector", "bm25", "hibrida")
RRF_K = 60  # La constante del artículo original de RRF (Cormack et al., 2009).
CANDIDATOS = 20  # Cuántos trae cada búsqueda y cuántos califica el reranker.


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: cada lista le suma 1 / (k + posición) a cada chunk.

    Solo usa posiciones, así que no importa que la distancia coseno y el puntaje BM25
    estén en escalas distintas. Un chunk que aparece arriba en varias listas sube.
    """
    puntajes: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for posicion, chunk_id in enumerate(ranking, start=1):
            puntajes[chunk_id] += 1 / (k + posicion)
    return sorted(puntajes.items(), key=lambda item: (-item[1], item[0]))


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        *,
        modo: Modo = "hibrida",
        client: LLMClient | None = None,
        reescribir: bool = False,
        rerank: bool = False,
        bm25: BM25Index | None = None,
        candidatos: int = CANDIDATOS,
    ) -> None:
        if (reescribir or rerank) and client is None:
            raise ValueError("reescribir y rerank necesitan un LLMClient")
        if modo not in MODOS:
            raise ValueError(f"modo desconocido: {modo}; opciones: {', '.join(MODOS)}")
        self.store = store
        self.modo = modo
        self.client = client
        self.con_reescritura = reescribir
        self.con_rerank = rerank
        self.candidatos = candidatos
        self.bm25 = bm25 or (BM25Index.from_store(store) if modo in ("bm25", "hibrida") else None)
        self.consultas: list[str] = []  # Las de la última búsqueda, para mostrarlas.
        self.degradado: list[str] = []  # Pasos con LLM que fallaron en la última búsqueda.

    def search(self, pregunta: str, k: int = 5, where: dict | None = None) -> list[Hit]:
        """Si la reescritura o el rerank fallan (el proveedor rechaza la salida, o se agotan
        reintentos y fallbacks), la búsqueda sigue sin ese paso en vez de romperse, y se
        anota en `self.degradado`. Agregado respecto del curso: con un solo proveedor, un
        400 de Groq cortaba toda la evaluación."""
        self.consultas = [pregunta]
        self.degradado = []
        if self.con_reescritura:
            try:
                self.consultas += rewrite_query(self.client, pregunta)
            except (AllProvidersFailedError, StructuredOutputError):
                self.degradado.append("reescritura")

        rankings: list[list[str]] = []
        for consulta in self.consultas:
            if self.modo in ("vector", "hibrida"):
                hits = self.store.search(consulta, k=self.candidatos, where=where)
                rankings.append([h.chunk_id for h in hits])
            if self.modo in ("bm25", "hibrida"):
                lex = self.bm25.search(consulta, k=self.candidatos, where=where)
                rankings.append([h.chunk_id for h in lex])

        ids = [chunk_id for chunk_id, _ in rrf(rankings)][: self.candidatos]
        hits = self.store.get_hits(ids, pregunta)
        if self.con_rerank:
            try:
                return rerank(self.client, pregunta, hits, k=k)
            except (AllProvidersFailedError, StructuredOutputError):
                self.degradado.append("rerank")
        return hits[:k]
