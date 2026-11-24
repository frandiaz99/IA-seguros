"""hit@k del retrieval sobre el golden, medido por cláusula.

    uv run scripts/eval_retrieval.py
    uv run scripts/eval_retrieval.py --k 1 3 5 --embedder fake
    uv run scripts/eval_retrieval.py --modos vector bm25 hibrida --detalle
    uv run scripts/eval_retrieval.py --modos hibrida hibrida+rerank

Adaptado del repo del curso. El original cuenta un acierto si el chunk viene del
**documento** esperado (`metadatos["fuente"]`). Acá todo el corpus es un solo PDF, así que
esa métrica daría siempre 1,00. Por eso cada hit se identifica como `fuente#codigo`
(por ejemplo `condiciones/fedpat_automotores_2025.pdf#CG-RH 2.1`) y una pregunta cuenta
como acierto en k si en el top-k aparece **alguna** de sus `fuentes_esperadas`.

Solo se evalúan las preguntas con fuentes de las condiciones; las que solo dependen de la
póliza (`polizas#…`) miden herramientas, no retrieval. Para las preguntas fuera de alcance
(`fuera_de_corpus`) imprime el primer hit y su distancia: sirve para calibrar `UMBRAL`.
Los modos con `reescritura` o `rerank` llaman al LLM.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from knowledge.embeddings import make_embedder  # noqa: E402
from knowledge.rag import UMBRAL  # noqa: E402
from knowledge.retrieval import Retriever  # noqa: E402
from knowledge.store import COLLECTION, STORE_PATH, EmbeddingMismatch, open_store  # noqa: E402
from polizas import DB_PATH, consultar_poliza, crear_db, filtro_clausulas  # noqa: E402
from polizas.busqueda import buscar_en_poliza  # noqa: E402

DEFAULT_GOLDEN = ROOT / "data" / "golden" / "golden_v1.jsonl"
PREFIJO_CORPUS = "condiciones/"
_POLIZA = re.compile(r"p[oó]liza\s+(\d{4})", re.IGNORECASE)
MODOS = (
    "vector",
    "bm25",
    "hibrida",
    "vector+reescritura",
    # `+plan`: si la pregunta nombra una póliza, busca solo en las cláusulas de su plan.
    "vector+plan",
    "hibrida+plan",
    # `+doble`: con filtro (lo que aplica) + sin filtro (hasta 2 que el plan no incluye).
    "vector+doble",
    # BM25 con LLM: sirven sin embeddings reales (por ejemplo, con solo la llave de Groq).
    "bm25+reescritura",
    "bm25+rerank",
    "bm25+reescritura+rerank",
    "hibrida+reescritura",
    "hibrida+rerank",
    "hibrida+reescritura+rerank",
)


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def esperadas(caso: dict) -> list[str]:
    """Las fuentes del caso que están en el corpus indexado (no las de la póliza)."""
    return [f for f in caso.get("fuentes_esperadas") or [] if f.startswith(PREFIJO_CORPUS)]


def clave(metadatos: dict) -> str:
    """`fuente#codigo` si el chunk es una cláusula; si no, solo `fuente`."""
    fuente = metadatos.get("fuente", "?")
    return f"{fuente}#{metadatos['codigo']}" if metadatos.get("codigo") else fuente


def hit_at_k(recuperadas: list[str], esperadas: list[str], k: int) -> bool:
    return any(e in recuperadas[:k] for e in esperadas)


def posicion(recuperadas: list[str], esperadas: list[str]) -> int | None:
    """Posición (desde 1) de la primera fuente esperada que aparece, o None."""
    for i, r in enumerate(recuperadas, start=1):
        if r in esperadas:
            return i
    return None


def usa_llm(modo: str) -> bool:
    return bool({"reescritura", "rerank"} & set(modo.split("+")))


def usa_plan(modo: str) -> bool:
    return "plan" in modo.split("+")


def numero_de_poliza(pregunta: str) -> str | None:
    """El número de póliza que nombra la pregunta ("póliza 1002", "Póliza 1003:")."""
    match = _POLIZA.search(pregunta)
    return match.group(1) if match else None


def poliza_para(pregunta: str, db: Path) -> dict | None:
    """La póliza que nombra la pregunta, o None.

    En la evaluación, el número sale de la pregunta con una expresión regular. En el
    agente lo va a dar la herramienta `consultar_poliza`.
    """
    numero = numero_de_poliza(pregunta)
    return consultar_poliza(numero, db) if numero else None


def filtro_para(pregunta: str, db: Path) -> dict | None:
    """`where` con las cláusulas del plan de la póliza que nombra la pregunta, o None."""
    poliza = poliza_para(pregunta, db)
    return filtro_clausulas(poliza) if poliza else None


def celda(recuperadas: list[str], extras: list[str], esperadas: list[str]) -> str:
    """Posición en el plan, "fuera" si solo llegó marcada como fuera del plan, o "—"."""
    pos = posicion(recuperadas, esperadas)
    if pos:
        return str(pos)
    return "fuera" if any(e in extras for e in esperadas) else "—"


def usa_doble(modo: str) -> bool:
    return "doble" in modo.split("+")


def acierto(recuperadas: list[str], extras: list[str], esperadas: list[str], k: int) -> bool:
    """hit@k, más las cláusulas fuera del plan que agrega la búsqueda doble (hasta 2)."""
    return hit_at_k(recuperadas, esperadas, k) or any(e in extras for e in esperadas)


def make_retriever(store, modo: str, client=None) -> Retriever:
    base, *pasos = modo.split("+")  # `plan` no es del retriever: es el `where` de cada pregunta.
    return Retriever(
        store,
        modo=base,
        client=client,
        reescribir="reescritura" in pasos,
        rerank="rerank" in pasos,
    )


def build_llm_client():
    from core.config import get_settings
    from core.llm_client import LLMClient

    return LLMClient.from_settings(get_settings())


def tabla(
    preguntas: list[dict],
    recuperadas: dict[str, dict[str, list[str]]],
    ks: list[int],
    extras: dict[str, dict[str, list[str]]] | None = None,
) -> list[str]:
    modos = list(recuperadas)
    extras = extras or {}
    ancho = max(len(m) for m in modos)
    lineas = [f"{'modo'.ljust(ancho)}  " + "  ".join(f"hit@{k}" for k in ks)]
    for modo in modos:
        valores = []
        for k in ks:
            aciertos = sum(
                acierto(
                    recuperadas[modo][q["id"]],
                    extras.get(modo, {}).get(q["id"], []),
                    esperadas(q),
                    k,
                )
                for q in preguntas
            )
            valores.append(f"{aciertos / len(preguntas):.2f}".ljust(len(f"hit@{k}")))
        lineas.append((f"{modo.ljust(ancho)}  " + "  ".join(valores)).rstrip())
    return lineas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mide hit@k del retrieval por cláusula.")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--embedder", choices=("gemini", "fake"), default="gemini")
    parser.add_argument("--modos", nargs="+", choices=MODOS, default=["vector"])
    parser.add_argument("--detalle", action="store_true", help="Posición por pregunta y modo.")
    parser.add_argument("--store", default=STORE_PATH, help=f"Carpeta del índice ({STORE_PATH}).")
    parser.add_argument("--collection", default=COLLECTION, help=argparse.SUPPRESS)
    parser.add_argument("--db", type=Path, default=DB_PATH, help=f"Pólizas ({DB_PATH}).")
    args = parser.parse_args(argv)

    try:
        store = open_store(make_embedder(args.embedder), path=args.store, name=args.collection)
    except (EmbeddingMismatch, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    if store.count() == 0:
        print(
            "El índice está vacío: corre `uv run scripts/ingest_docs.py data/docs`.",
            file=sys.stderr,
        )
        return 2

    modos = list(dict.fromkeys(args.modos))
    client = build_llm_client() if any(usa_llm(modo) for modo in modos) else None
    if any(usa_plan(m) or usa_doble(m) for m in modos) and not args.db.exists():
        crear_db(args.db)  # Las pólizas simuladas son deterministas: se pueden regenerar.
    golden = load_golden(args.golden)
    ks = sorted(set(args.k))
    k_max = ks[-1]
    preguntas = [q for q in golden if esperadas(q)]
    fuera = [q for q in golden if q.get("fuera_de_corpus")]

    recuperadas: dict[str, dict[str, list[str]]] = {}
    extras: dict[str, dict[str, list[str]]] = {}  # búsqueda doble: cláusulas fuera del plan
    primeros: dict[str, dict[str, str]] = {}
    degradadas: dict[str, list[str]] = {}  # ids donde falló un paso con LLM, por modo
    for modo in modos:
        retriever = make_retriever(store, modo, client)
        recuperadas[modo] = {}
        extras[modo] = {}
        degradadas[modo] = []
        for q in preguntas:
            poliza = poliza_para(q["pregunta"], args.db) if usa_doble(modo) else None
            if poliza:
                hits = buscar_en_poliza(retriever, q["pregunta"], poliza, k=k_max)
                recuperadas[modo][q["id"]] = [
                    clave(h.metadatos) for h in hits if h.metadatos["en_plan"]
                ]
                extras[modo][q["id"]] = [
                    clave(h.metadatos) for h in hits if not h.metadatos["en_plan"]
                ]
            else:
                where = filtro_para(q["pregunta"], args.db) if usa_plan(modo) else None
                hits = retriever.search(q["pregunta"], k=k_max, where=where)
                recuperadas[modo][q["id"]] = [clave(h.metadatos) for h in hits]
            if retriever.degradado:
                degradadas[modo].append(f"{q['id']} ({'+'.join(retriever.degradado)})")
        primeros[modo] = {}
        for q in fuera:
            hits = retriever.search(q["pregunta"], k=1)
            if not hits:
                primeros[modo][q["id"]] = "sin hits"
                continue
            primero = f"{clave(hits[0].metadatos)} a {hits[0].distancia:.3f}"
            if modo == "vector":  # El umbral de distancia solo filtra en modo vector.
                primero += " (se descarta)" if hits[0].distancia > UMBRAL else " (pasa el umbral)"
            primeros[modo][q["id"]] = primero

    print(
        f"hit@k por cláusula sobre {args.golden.name} "
        f"({len(preguntas)} preguntas con fuente en las condiciones, embedder {args.embedder})\n"
    )
    print("\n".join(tabla(preguntas, recuperadas, ks, extras)))

    con_poliza = [q for q in preguntas if numero_de_poliza(q["pregunta"])]
    if con_poliza and any(usa_plan(modo) or usa_doble(modo) for modo in modos):
        print(f"\nSolo las {len(con_poliza)} preguntas que nombran una póliza:")
        print("\n".join(tabla(con_poliza, recuperadas, ks, extras)))

    ancho = max(len(m) for m in modos)
    print(f"\nFalladas en k={k_max}:")
    for modo in modos:
        falladas = [
            q["id"]
            for q in preguntas
            if not acierto(
                recuperadas[modo][q["id"]], extras[modo].get(q["id"], []), esperadas(q), k_max
            )
        ]
        print(f"  {modo.ljust(ancho)}  {', '.join(falladas) or '—'}")

    marcadas: dict[str, list[str]] = {}
    for modo in modos:
        marcadas[modo] = []
        for q in preguntas:
            llegaron = [e for e in esperadas(q) if e in extras[modo].get(q["id"], [])]
            if llegaron:
                codigos = ", ".join(e.split("#", 1)[1] for e in llegaron)
                marcadas[modo].append(f"{q['id']}: {codigos}")
    if any(marcadas.values()):
        print("\nCláusulas esperadas que llegaron marcadas como fuera del plan:")
        for modo in modos:
            if marcadas[modo]:
                print(f"  {modo.ljust(ancho)}  {'; '.join(marcadas[modo])}")

    if any(degradadas.values()):
        print("\nPreguntas donde un paso con LLM falló y se siguió sin él:")
        for modo in modos:
            if degradadas[modo]:
                print(f"  {modo.ljust(ancho)}  {', '.join(degradadas[modo])}")

    if args.detalle:
        print(f"\nPosición de la primera cláusula esperada (— = fuera del top-{k_max}):")
        print("  id   " + "  ".join(m.ljust(len(m)) for m in modos) + "  pregunta")
        for q in preguntas:
            celdas = [
                celda(recuperadas[m][q["id"]], extras[m].get(q["id"], []), esperadas(q)).ljust(
                    len(m)
                )
                for m in modos
            ]
            print(f"  {q['id']}  " + "  ".join(celdas) + f"  {q['pregunta']}")

    if fuera:
        print(f"\nFuera de alcance, primer hit (UMBRAL actual: {UMBRAL}):")
        for q in fuera:
            print(f"  {q['id']} {q['pregunta']}")
            for modo in modos:
                print(f"     {modo.ljust(ancho)}  {primeros[modo][q['id']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
