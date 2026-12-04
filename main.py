"""CLI del agente de seguro automotor.

    uv run main.py "Tengo la póliza 1002 y el granizo me abolló el techo, ¿me lo cubren?"
    uv run main.py --sin-traza "¿Cuánto tiempo tengo para denunciar un siniestro?"

Por defecto corre el grafo de LangGraph (`agents/grafo.py`), con checkpoints en
`var/checkpoints.db` y aprobación humana antes de cada denuncia:

    # 1. El cliente pide la denuncia: la ejecución se pausa (código de salida 3)
    uv run main.py --ejecucion d1 "Póliza 1003: ayer me robaron el auto, quiero hacer la denuncia"
    # 2. Una persona la aprueba (o la rechaza), desde otra terminal o más tarde
    uv run main.py --reanudar d1 --decision si

    # Reanudación tras una caída: el proveedor "se cae" en la 3.ª llamada al LLM
    uv run main.py --ejecucion r1 --falla-en 3 "Póliza 1002: ¿me cubren el granizo?"
    uv run main.py --reanudar r1

    uv run main.py --agent react "..."   # el ReAct en un ciclo while, sin checkpoints
    uv run main.py --dibujar             # el grafo en Mermaid, sin llamar al LLM

Imprime la traza (pensamiento, herramienta, observación), la respuesta, el motivo de
parada y el costo. Antes: `uv run scripts/simular_polizas.py` y
`uv run scripts/ingest_docs.py data/docs`.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from contextlib import ExitStack
from datetime import UTC, datetime

from agents.grafo import AgenteGrafo, abrir_checkpointer, dibujar, esperando
from agents.react_agent import ReActAgent
from agents.tools import ToolRunner
from core.config import get_settings
from core.fallas import ClienteConFalla
from core.llm_client import LLMClient
from polizas import DB_PATH, crear_db
from tools.seguros import herramientas

GRIS, AMARILLO, FIN = "\033[90m", "\033[33m", "\033[0m"
TOOL_LOG_PATH = "logs/tools.jsonl"
SALIDA_PAUSA = 3  # la ejecución espera una aprobación: no es un error ni una respuesta


def _mostrar(kind: str, data: dict) -> None:
    if kind == "paso":
        paso = data["paso"]
        print(f"{GRIS}[{data['n']}] {paso.pensamiento}{FIN}")
        if paso.accion == "usar_herramienta":
            print(f"{GRIS}    → {paso.herramienta} {paso.argumentos_json or '{}'}{FIN}")
    elif kind == "observacion":
        texto = json.dumps(data["observacion"], ensure_ascii=False)
        print(f"{GRIS}    ← {texto[:300]}{'…' if len(texto) > 300 else ''}{FIN}")
    elif kind == "reanudada":
        print(f"{GRIS}(reanudada con {data['pasos']} pasos ya guardados){FIN}")


def decision(respuesta: str) -> dict:
    """Lo que entra a `Command(resume=...)`: qué se decidió, quién y cuándo (auditoría)."""
    return {
        "aprobada": respuesta == "si",
        "quien": getpass.getuser(),
        "cuando": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agente de consultas de seguro automotor.")
    parser.add_argument("pregunta", nargs="?")
    parser.add_argument("--agent", choices=("grafo", "react"), default="grafo")
    parser.add_argument("--rol", choices=("asegurado", "lectura"), default="asegurado")
    parser.add_argument("--sin-traza", action="store_true", help="Solo la respuesta.")
    parser.add_argument("--ejecucion", help="Id de una ejecución nueva del grafo.")
    parser.add_argument("--reanudar", metavar="ID", help="Sigue una ejecución guardada.")
    parser.add_argument("--decision", choices=("si", "no"), help="Aprueba o rechaza la pausa.")
    parser.add_argument(
        "--sin-aprobacion", action="store_true", help="Las denuncias no esperan a una persona."
    )
    parser.add_argument("--falla-en", type=int, metavar="N", help="Simula una caída del LLM.")
    parser.add_argument("--dibujar", action="store_true", help="El grafo en Mermaid.")
    args = parser.parse_args(argv)
    if args.dibujar:
        return args
    if args.reanudar and args.pregunta:
        parser.error("--reanudar sigue una ejecución guardada: no lleva pregunta.")
    if not args.reanudar and not args.pregunta:
        parser.error("falta la pregunta (o --reanudar ID).")
    if args.decision and not args.reanudar:
        parser.error("--decision va con --reanudar ID.")
    if args.agent == "react" and (args.reanudar or args.ejecucion):
        parser.error("--ejecucion y --reanudar son del grafo: el ReAct no guarda checkpoints.")
    return args


def _herramientas() -> list:
    """El retriever real (Chroma + embeddings de Gemini). Aparte, para usar otro en tests."""
    from knowledge.embeddings import make_embedder
    from knowledge.retrieval import Retriever
    from knowledge.store import open_store

    return herramientas(Retriever(open_store(make_embedder("gemini")), modo="vector"))


def run_agent(args: argparse.Namespace, client: LLMClient, tools: list) -> int:
    if args.falla_en:
        client = ClienteConFalla(client, args.falla_en)
    runner = ToolRunner(tools, rol=args.rol, log_path=TOOL_LOG_PATH)
    on_event = None if args.sin_traza else _mostrar
    ejecucion = espera = None

    if args.agent == "react":
        resultado = ReActAgent(client, tools, runner=runner, on_event=on_event).run(args.pregunta)
    else:
        with ExitStack() as stack:
            agente = AgenteGrafo(
                client,
                tools,
                runner=runner,
                checkpointer=stack.enter_context(abrir_checkpointer()),
                aprobacion=not args.sin_aprobacion,
                on_event=on_event,
            )
            try:
                if args.reanudar:
                    dec = decision(args.decision) if args.decision else None
                    resultado = agente.reanudar(args.reanudar, dec)
                else:
                    resultado = agente.run(args.pregunta, ejecucion=args.ejecucion)
            except (LookupError, ValueError) as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
            ejecucion = agente.ejecucion
            espera = esperando(agente.estado(ejecucion))

    if espera:
        argumentos = json.dumps(espera["argumentos"], ensure_ascii=False)
        print(f"\n{AMARILLO}En pausa: la ejecución {ejecucion} espera aprobación para")
        print(f"  {espera['herramienta']} {argumentos}")
        print(f"Aprobar:  uv run main.py --reanudar {ejecucion} --decision si")
        print(f"Rechazar: uv run main.py --reanudar {ejecucion} --decision no{FIN}")
    else:
        print(f"\n{resultado.respuesta or '(sin respuesta)'}")
        if resultado.motivo == "error" and ejecucion:
            print(f"{GRIS}Quedó guardada: uv run main.py --reanudar {ejecucion}{FIN}")
    print(
        f"{GRIS}motivo: {resultado.motivo} · {len(resultado.traza)} herramientas · "
        f"{resultado.llamadas} llamadas al LLM · {resultado.tokens} tokens · "
        f"USD {resultado.cost_usd:.5f} · {resultado.latency_ms / 1000:.1f} s"
        f"{f' · ejecución {ejecucion}' if ejecucion else ''}{FIN}"
    )
    if resultado.motivo == "aprobacion":
        return SALIDA_PAUSA
    return 0 if resultado.motivo == "respuesta" else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dibujar:
        print(dibujar())
        return 0
    if not DB_PATH.exists():
        crear_db()
    return run_agent(args, LLMClient.from_settings(get_settings()), _herramientas())


if __name__ == "__main__":
    sys.exit(main())
