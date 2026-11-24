"""CLI del agente de seguro automotor.

    uv run main.py "Tengo la póliza 1002 y el granizo me abolló el techo, ¿me lo cubren?"
    uv run main.py --rol lectura "Póliza 1004: ayer choqué, quiero hacer la denuncia"
    uv run main.py --sin-traza "¿Cuánto tiempo tengo para denunciar un siniestro?"

Imprime la traza (pensamiento, herramienta, observación), la respuesta, el motivo de
parada y el costo. Antes: `uv run scripts/simular_polizas.py` y
`uv run scripts/ingest_docs.py data/docs`.
"""

from __future__ import annotations

import argparse
import json
import sys

from agents.react_agent import ReActAgent
from agents.tools import ToolRunner
from core.config import get_settings
from core.llm_client import LLMClient
from knowledge.embeddings import make_embedder
from knowledge.retrieval import Retriever
from knowledge.store import open_store
from polizas import DB_PATH, crear_db
from tools.seguros import herramientas

GRIS, FIN = "\033[90m", "\033[0m"


def _mostrar(kind: str, data: dict) -> None:
    if kind == "paso":
        paso = data["paso"]
        print(f"{GRIS}[{data['n']}] {paso.pensamiento}{FIN}")
        if paso.accion == "usar_herramienta":
            print(f"{GRIS}    → {paso.herramienta} {paso.argumentos_json or '{}'}{FIN}")
    elif kind == "observacion":
        texto = json.dumps(data["observacion"], ensure_ascii=False)
        print(f"{GRIS}    ← {texto[:300]}{'…' if len(texto) > 300 else ''}{FIN}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agente de consultas de seguro automotor.")
    parser.add_argument("pregunta")
    parser.add_argument("--rol", choices=("asegurado", "lectura"), default="asegurado")
    parser.add_argument("--sin-traza", action="store_true", help="Solo la respuesta.")
    args = parser.parse_args(argv)

    if not DB_PATH.exists():
        crear_db()
    client = LLMClient.from_settings(get_settings())
    retriever = Retriever(open_store(make_embedder("gemini")), modo="vector")
    tools = herramientas(retriever)
    agent = ReActAgent(
        client,
        tools,
        runner=ToolRunner(tools, rol=args.rol, log_path="logs/tools.jsonl"),
        on_event=None if args.sin_traza else _mostrar,
    )
    resultado = agent.run(args.pregunta)
    print(f"\n{resultado.respuesta or '(sin respuesta)'}")
    print(
        f"{GRIS}motivo: {resultado.motivo} · {len(resultado.traza)} herramientas · "
        f"{resultado.llamadas} llamadas al LLM · {resultado.tokens} tokens · "
        f"USD {resultado.cost_usd:.5f} · {resultado.latency_ms / 1000:.1f} s{FIN}"
    )
    return 0 if resultado.motivo == "respuesta" else 1


if __name__ == "__main__":
    sys.exit(main())
