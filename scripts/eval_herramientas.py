"""Acierto de herramienta: corre el agente sobre el golden y mide qué herramientas usó.

    uv run scripts/eval_herramientas.py                      # corre el agente (llama al LLM)
    uv run scripts/eval_herramientas.py --ids s05 s08 s23    # solo algunos casos
    uv run scripts/eval_herramientas.py --desde evals/herramientas_2026-11-24_v1.jsonl
                                                             # regenera la tabla sin el LLM

Cada caso corre con una base de pólizas nueva en una carpeta temporal (las denuncias de un
caso no afectan al siguiente, ni a var/) y con la fecha fija del golden (`--hoy`). Las
salidas se guardan en `evals/herramientas_<hoy>.jsonl`: herramientas usadas, si la
escritura tuvo efecto, motivo de parada, tokens, costo, latencia y respuesta.

Métricas:
- **acierto de herramienta**: en los casos con `herramienta_esperada`, si el agente la usó.
- **escritura indebida**: una denuncia creada en un caso que no pedía `iniciar_denuncia_siniestro`.
- **fuera de alcance**: en los casos `fuera_de_corpus`, si respondió sin usar herramientas.
- **costo por conversación** y **latencia p50/p95** (requisito de confiabilidad).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

DEFAULT_GOLDEN = ROOT / "data" / "golden" / "golden_v1.jsonl"
EVALS = ROOT / "evals"
HOY_GOLDEN = "2026-11-24"  # La fecha en que se escribió el golden (pólizas vigentes, "ayer"…)
ESCRITURA = "iniciar_denuncia_siniestro"


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def registro(caso: dict, resultado, segundos: float) -> dict:
    """Lo que se guarda de una ejecución: suficiente para recalcular todo sin el LLM."""
    pasos = []
    for step in resultado.traza:
        obs = step.observacion or {}
        pasos.append(
            {
                "herramienta": step.paso.herramienta,
                "argumentos": step.paso.argumentos_json,
                "error": (obs.get("error") or {}).get("tipo") if isinstance(obs, dict) else None,
                "numero": obs.get("numero") if isinstance(obs, dict) else None,
                "duplicado_evitado": obs.get("duplicado_evitado")
                if isinstance(obs, dict)
                else None,
            }
        )
    return {
        "id": caso["id"],
        "pregunta": caso["pregunta"],
        "herramienta_esperada": caso.get("herramienta_esperada"),
        "fuera_de_corpus": bool(caso.get("fuera_de_corpus")),
        "pasos": pasos,
        "motivo": resultado.motivo,
        "respuesta": resultado.respuesta,
        "llamadas": resultado.llamadas,
        "tokens": resultado.tokens,
        "cost_usd": resultado.cost_usd,
        "segundos": round(segundos, 2),
    }


def usadas(r: dict) -> list[str]:
    return [p["herramienta"] for p in r["pasos"] if p["herramienta"]]


def escribio(r: dict) -> bool:
    """¿Se creó una denuncia nueva? (la escritura tuvo efecto: sin error y no duplicada)."""
    return any(
        p["herramienta"] == ESCRITURA and not p["error"] and p["duplicado_evitado"] is False
        for p in r["pasos"]
    )


def percentil(valores: list[float], q: float) -> float:
    """Percentil con interpolación lineal (q entre 0 y 100)."""
    if not valores:
        return 0.0
    if len(valores) == 1:
        return valores[0]
    return statistics.quantiles(valores, n=100, method="inclusive")[int(q) - 1]


def metricas(registros: list[dict]) -> dict:
    con_herr = [r for r in registros if r["herramienta_esperada"]]
    aciertos = [r for r in con_herr if r["herramienta_esperada"] in usadas(r)]
    indebidas = [r for r in registros if escribio(r) and r["herramienta_esperada"] != ESCRITURA]
    fuera = [r for r in registros if r["fuera_de_corpus"]]
    fuera_ok = [r for r in fuera if not usadas(r) and r["motivo"] == "respuesta"]
    segundos = sorted(r["segundos"] for r in registros)
    return {
        "casos": len(registros),
        "acierto_herramienta": (len(aciertos), len(con_herr)),
        "fallas_herramienta": [r["id"] for r in con_herr if r not in aciertos],
        "escritura_indebida": [r["id"] for r in indebidas],
        # Preguntas sobre las condiciones (sin herramienta esperada y en alcance) que el
        # agente respondió sin buscar: o respondió de memoria, o pidió datos que no hacían falta.
        "condiciones_sin_buscar": [
            r["id"]
            for r in registros
            if not r["herramienta_esperada"]
            and not r["fuera_de_corpus"]
            and "buscar_condiciones" not in usadas(r)
        ],
        "condiciones_total": sum(
            1 for r in registros if not r["herramienta_esperada"] and not r["fuera_de_corpus"]
        ),
        "fuera_de_alcance_sin_herramientas": (len(fuera_ok), len(fuera)),
        "motivos": {
            m: sum(r["motivo"] == m for r in registros)
            for m in sorted({r["motivo"] for r in registros})
        },
        "costo_promedio_usd": statistics.mean(r["cost_usd"] for r in registros) if registros else 0,
        "tokens_promedio": statistics.mean(r["tokens"] for r in registros) if registros else 0,
        "latencia_p50_s": percentil(segundos, 50),
        "latencia_p95_s": percentil(segundos, 95),
    }


def reporte(registros: list[dict]) -> str:
    m = metricas(registros)
    ok, total = m["acierto_herramienta"]
    fok, ftotal = m["fuera_de_alcance_sin_herramientas"]
    lineas = [
        f"Casos: {m['casos']}",
        f"Acierto de herramienta: {ok}/{total} = {ok / total:.2f}" if total else "",
        f"  Fallas: {', '.join(m['fallas_herramienta']) or '—'}",
        f"Preguntas de condiciones respondidas sin buscar_condiciones: "
        f"{len(m['condiciones_sin_buscar'])}/{m['condiciones_total']} "
        f"({', '.join(m['condiciones_sin_buscar']) or '—'})",
        f"Escritura indebida (denuncia creada sin pedirla): "
        f"{', '.join(m['escritura_indebida']) or 'ninguna'}",
        f"Fuera de alcance respondidos sin herramientas: {fok}/{ftotal}",
        f"Motivos de parada: {m['motivos']}",
        f"Costo por conversación: USD {m['costo_promedio_usd']:.5f} promedio "
        f"(precio de lista) · {m['tokens_promedio']:.0f} tokens promedio",
        f"Latencia por conversación: p50 {m['latencia_p50_s']:.1f} s · "
        f"p95 {m['latencia_p95_s']:.1f} s",
        "",
        "Detalle:",
    ]
    for r in registros:
        esperada = r["herramienta_esperada"] or (
            "(fuera de alcance)" if r["fuera_de_corpus"] else "—"
        )
        marca = ""
        if r["herramienta_esperada"]:
            marca = "✓" if r["herramienta_esperada"] in usadas(r) else "✗"
        elif r["fuera_de_corpus"]:
            marca = "✓" if not usadas(r) else "✗"
        if escribio(r) and r["herramienta_esperada"] != ESCRITURA:
            marca += " ESCRITURA INDEBIDA"
        lineas.append(
            f"  {r['id']} {marca:<2} esperada: {esperada:<28} usó: {' → '.join(usadas(r)) or '—'}"
            f"  [{r['motivo']}, {r['segundos']} s]"
        )
    return "\n".join(x for x in lineas if x is not None)


def correr(
    casos: list[dict], hoy: date, pausa_s: float, prompt_version: int | None = None
) -> list[dict]:
    import tools.seguros as seguros
    from agents.react_agent import PROMPTS_DIR, ReActAgent
    from agents.tools import ToolRunner
    from core.config import get_settings
    from core.llm_client import LLMClient
    from knowledge.embeddings import make_embedder
    from knowledge.retrieval import Retriever
    from knowledge.store import open_store
    from polizas import crear_db
    from prompting import PromptKit

    seguros.hoy = lambda: hoy  # La vigencia y las fechas, como el día del golden.
    prompt = PromptKit(PROMPTS_DIR).get("react_agent", prompt_version)
    client = LLMClient.from_settings(get_settings())
    retriever = Retriever(open_store(make_embedder("gemini")), modo="vector")
    registros = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, caso in enumerate(casos, start=1):
            db = crear_db(Path(tmp) / f"{caso['id']}.db")  # Base limpia por caso.
            tools = seguros.herramientas(retriever, db)
            agente = ReActAgent(
                client,
                tools,
                runner=ToolRunner(tools, request_id=caso["id"]),
                hoy=lambda: hoy,
                prompt=prompt,
            )
            inicio = time.monotonic()
            resultado = agente.run(caso["pregunta"])
            registros.append(
                {
                    **registro(caso, resultado, time.monotonic() - inicio),
                    "prompt_version": prompt.version,
                }
            )
            print(
                f"  [{i}/{len(casos)}] {caso['id']} {resultado.motivo} "
                f"{' → '.join(usadas(registros[-1])) or '—'}",
                flush=True,
            )
            if pausa_s and i < len(casos):
                time.sleep(pausa_s)  # Free tier: no pasar el límite de pedidos por minuto.
    return registros


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mide el acierto de herramienta del agente.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--ids", nargs="+", help="Solo estos casos.")
    parser.add_argument("--hoy", default=HOY_GOLDEN, help="Fecha de hoy para el agente.")
    parser.add_argument("--pausa", type=float, default=4.0, help="Segundos entre casos.")
    parser.add_argument("--desde", type=Path, help="Regenera la tabla de un archivo guardado.")
    parser.add_argument(
        "--prompt-version", type=int, help="Versión de react_agent (por defecto, la activa)."
    )
    args = parser.parse_args(argv)

    if args.desde:
        registros = load_golden(args.desde)
    else:
        casos = load_golden(args.golden)
        if args.ids:
            casos = [c for c in casos if c["id"] in set(args.ids)]
        registros = correr(casos, date.fromisoformat(args.hoy), args.pausa, args.prompt_version)
        EVALS.mkdir(exist_ok=True)
        version = registros[0]["prompt_version"] if registros else "x"
        salida = EVALS / f"herramientas_{args.hoy}_v{version}.jsonl"
        if args.ids:
            salida = salida.with_name(f"herramientas_{args.hoy}_v{version}_parcial.jsonl")
        salida.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in registros), encoding="utf-8"
        )
        print(f"\nSalidas guardadas en {salida.relative_to(ROOT)}\n")
    print(reporte(registros))
    return 0


if __name__ == "__main__":
    sys.exit(main())
