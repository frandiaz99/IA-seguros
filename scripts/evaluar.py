"""Evalúa al agente completo: corre el golden, juzga cada respuesta y revisa la trayectoria.

    uv run scripts/evaluar.py --ids s05 s12 s23           # unos casos (llama al LLM)
    uv run scripts/evaluar.py                             # los 31 casos con el grafo
    uv run scripts/evaluar.py --modos grafo react         # compara dos configuraciones
    uv run scripts/evaluar.py --prompt-version 3          # otra versión de react_agent
    uv run scripts/evaluar.py --repeticiones 3            # 93 muestras para p50/p95
    uv run scripts/evaluar.py --etiqueta "recorte 900"    # nombre de la configuración
    uv run scripts/evaluar.py --desde evals/agente_2026-11-24_grafo_v2.jsonl
                                      evals/agente_2026-11-24_grafo_v3.jsonl
                                                          # la tabla, sin llamar al modelo

Basado en `scripts/evaluar.py` del curso (Clase 13). Cada caso corre con una base de
pólizas nueva y con la fecha del golden, como `scripts/eval_herramientas.py`. El grafo
corre sin pausa de aprobación: la evaluación mide qué decide el agente, y una denuncia
aprobada deja el mismo rastro que una sin pausa.

Por cada caso guarda la ejecución (herramientas, motivo, costo, latencia, respuesta), el
veredicto del juez (hecho por hecho, si contradice y por qué) y la trayectoria. Con eso,
`--desde` recalcula todas las métricas sin llamar a nadie.

Métricas:
- **exactitud**: respuestas correctas según el juez (todos los hechos, sin contradecir
  ninguno), en total y por categoría (condiciones, con herramienta, fuera de alcance).
- **trayectoria**: si usó las herramientas esperadas, en orden (`evaluacion/trayectoria.py`).
- **acierto de herramienta** y **escritura indebida**, como en `eval_herramientas.py`.
- **costo por conversación** (agente, a precio de lista), **costo del juez** aparte, y
  **latencia p50/p95** con la cantidad de muestras.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from evaluacion.trayectoria import comparar, esperadas  # noqa: E402
from scripts.eval_herramientas import (  # noqa: E402
    DEFAULT_GOLDEN,
    ESCRITURA,
    EVALS,
    HOY_GOLDEN,
    escribio,
    load_golden,
    percentil,
    registro,
    usadas,
)

MODOS = ("grafo", "react")
CATEGORIAS = ("condiciones", "herramienta", "fuera de alcance")


def categoria(caso: dict) -> str:
    if caso.get("herramienta_esperada"):
        return "herramienta"
    if caso.get("fuera_de_corpus"):
        return "fuera de alcance"
    return "condiciones"


def evaluar_caso(caso: dict, correr: Callable, juez_client, *, modo: str, rep: int = 1) -> dict:
    """Corre un caso, lo juzga y revisa su trayectoria. `correr(caso)` → (resultado, s)."""
    from evaluacion.juez import juzgar

    resultado, segundos = correr(caso)
    r = registro(caso, resultado, segundos)
    with juez_client.track() as uso_juez:
        veredicto = juzgar(juez_client, caso["pregunta"], resultado.respuesta, caso["hechos"])
    t = comparar(esperadas(caso), usadas(r))
    return {
        **r,
        "modo": modo,
        "repeticion": rep,
        "categoria": categoria(caso),
        "hechos": caso["hechos"],
        "veredicto": {**veredicto.model_dump(), "correcta": veredicto.correcta},
        "juez_cost_usd": uso_juez.cost_usd,
        "trayectoria": {
            "esperadas": esperadas(caso),
            "exacta": t.exacta,
            "ordenada": t.ordenada,
            "precision": t.precision,
            "recall": t.recall,
        },
    }


def _fraccion(ok: int, total: int) -> str:
    return f"{ok}/{total} = {ok / total:.2f}" if total else "—"


def metricas(registros: list[dict]) -> dict:
    correctas = [r for r in registros if r["veredicto"]["correcta"]]
    por_cat = {}
    for cat in CATEGORIAS:
        de_cat = [r for r in registros if r["categoria"] == cat]
        por_cat[cat] = (sum(r["veredicto"]["correcta"] for r in de_cat), len(de_cat))
    con_herr = [r for r in registros if r["herramienta_esperada"]]
    segundos = sorted(r["segundos"] for r in registros)
    return {
        "muestras": len(registros),
        "exactitud": (len(correctas), len(registros)),
        "por_categoria": por_cat,
        "contradicciones": sum(r["veredicto"]["contradice"] for r in registros),
        "trayectoria_ordenada": (
            sum(r["trayectoria"]["ordenada"] for r in registros),
            len(registros),
        ),
        "precision_trayectoria": statistics.mean(r["trayectoria"]["precision"] for r in registros)
        if registros
        else 0.0,
        "acierto_herramienta": (
            sum(r["herramienta_esperada"] in usadas(r) for r in con_herr),
            len(con_herr),
        ),
        "escritura_indebida": sorted(
            {r["id"] for r in registros if escribio(r) and r["herramienta_esperada"] != ESCRITURA}
        ),
        "costo_usd": statistics.mean(r["cost_usd"] for r in registros) if registros else 0.0,
        "juez_usd": sum(r.get("juez_cost_usd", 0.0) for r in registros),
        "p50_s": percentil(segundos, 50),
        "p95_s": percentil(segundos, 95),
    }


def configuracion(r: dict) -> str:
    """La columna de la tabla: el modo, la versión del prompt y la etiqueta, si las hay."""
    nombre = f"{r['modo']} v{r['prompt_version']}" if r.get("prompt_version") else r["modo"]
    return f"{nombre} ({r['etiqueta']})" if r.get("etiqueta") else nombre


def reporte(registros: list[dict]) -> str:
    modos = list(dict.fromkeys(configuracion(r) for r in registros))
    por_modo = {m: metricas([r for r in registros if configuracion(r) == m]) for m in modos}
    filas = [
        ("Exactitud (juez)", lambda m: _fraccion(*m["exactitud"])),
        *[
            (f"  {cat}", lambda m, cat=cat: _fraccion(*m["por_categoria"][cat]))
            for cat in CATEGORIAS
        ],
        ("Respuestas que contradicen un hecho", lambda m: str(m["contradicciones"])),
        ("Trayectoria en orden", lambda m: _fraccion(*m["trayectoria_ordenada"])),
        ("Precisión de la trayectoria", lambda m: f"{m['precision_trayectoria']:.2f}"),
        ("Acierto de herramienta", lambda m: _fraccion(*m["acierto_herramienta"])),
        ("Escritura indebida", lambda m: ", ".join(m["escritura_indebida"]) or "ninguna"),
        ("Costo por conversación (USD)", lambda m: f"{m['costo_usd']:.5f}"),
        ("Latencia p50 / p95 (s)", lambda m: f"{m['p50_s']:.1f} / {m['p95_s']:.1f}"),
        ("Muestras", lambda m: str(m["muestras"])),
        ("Costo del juez, total (USD)", lambda m: f"{m['juez_usd']:.5f}"),
    ]
    lineas = ["| Métrica | " + " | ".join(modos) + " |", "|---|" + "---|" * len(modos)]
    for nombre, f in filas:
        lineas.append(f"| {nombre} | " + " | ".join(f(por_modo[m]) for m in modos) + " |")

    lineas += ["", "Fallas (respuesta incorrecta o trayectoria fuera de orden):"]
    for r in registros:
        v, t = r["veredicto"], r["trayectoria"]
        if v["correcta"] and t["ordenada"]:
            continue
        faltan = [h for h, ok in zip(r["hechos"], v["hechos_cubiertos"], strict=True) if not ok]
        marcas = []
        if not v["correcta"]:
            marcas.append("CONTRADICE" if v["contradice"] else "INCOMPLETA")
        if not t["ordenada"]:
            marcas.append(f"TRAYECTORIA (esperaba {' → '.join(t['esperadas'])})")
        lineas.append(
            f"- {r['id']} [{configuracion(r)}#{r['repeticion']}] {' · '.join(marcas)} · usó: "
            f"{' → '.join(usadas(r)) or '—'} · motivo {r['motivo']}"
        )
        for h in faltan:
            lineas.append(f"    falta: {h}")
        if not v["correcta"]:
            lineas.append(f"    juez: {v['razon']}")
    return "\n".join(lineas)


def _corredor(modo: str, client, retriever, hoy: date, tmp: Path, prompt) -> Callable:
    """`correr(caso)` para un modo: base de pólizas nueva por caso y la fecha del golden."""
    from agents.grafo import AgenteGrafo
    from agents.react_agent import ReActAgent
    from agents.sesion import Sesion, herramientas_de
    from polizas import crear_db

    def correr(caso: dict):
        db = crear_db(tmp / f"{caso['id']}-{time.monotonic_ns()}.db")
        # Casos de la API web: `"sesion": {"cliente_id": "c1"}` o `{"cliente_id": null}`
        # (anónimo). Sin el campo, como siempre: sin sesión ni filtro de pólizas.
        sesion = None
        if "sesion" in caso and modo == "grafo":
            cliente = caso["sesion"].get("cliente_id")
            sesion = Sesion.de_cliente(cliente, db) if cliente else Sesion.anonima()
        tools, runner = herramientas_de(sesion, retriever, db, request_id=caso["id"])
        if modo == "grafo":
            agente = AgenteGrafo(
                client, tools, runner=runner, aprobacion=False, hoy=lambda: hoy, prompt=prompt
            )
        else:
            agente = ReActAgent(client, tools, runner=runner, hoy=lambda: hoy, prompt=prompt)
        inicio = time.monotonic()
        if sesion is not None:
            resultado = agente.run(caso["pregunta"], sesion=sesion)
        else:
            resultado = agente.run(caso["pregunta"])
        return resultado, time.monotonic() - inicio

    return correr


def correr_todo(
    casos: list[dict],
    modos: list[str],
    reps: int,
    hoy: date,
    pausa_s: float,
    prompt_version: int | None = None,
    guardar: Callable[[dict], None] | None = None,
    max_errores_seguidos: int = 3,
):
    import tools.seguros as seguros
    from agents.react_agent import PROMPTS_DIR
    from core.config import get_settings
    from core.llm_client import LLMClient
    from knowledge.embeddings import make_embedder
    from knowledge.retrieval import Retriever
    from knowledge.store import open_store
    from prompting import PromptKit

    seguros.hoy = lambda: hoy  # La vigencia y las fechas, como el día del golden.
    client = LLMClient.from_settings(get_settings())
    retriever = Retriever(open_store(make_embedder("gemini")), modo="vector")
    prompt = PromptKit(PROMPTS_DIR).get("react_agent", prompt_version)
    registros = []
    total = len(casos) * len(modos) * reps
    errores_seguidos = 0
    # ignore_cleanup_errors: en Windows, un archivo abierto no frena el guardado de resultados.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for modo in modos:
            correr = _corredor(modo, client, retriever, hoy, Path(tmp), prompt)
            for rep in range(1, reps + 1):
                for caso in casos:
                    r = evaluar_caso(caso, correr, client, modo=modo, rep=rep)
                    r["prompt_version"] = prompt.version
                    registros.append(r)
                    if guardar:
                        guardar(r)  # De a uno: un corte a mitad no pierde lo ya medido.
                    marca = "✓" if r["veredicto"]["correcta"] else "✗"
                    print(
                        f"  [{len(registros)}/{total}] {modo}#{rep} {caso['id']} {marca} "
                        f"{' → '.join(usadas(r)) or '—'} ({r['motivo']}, {r['segundos']} s)",
                        flush=True,
                    )
                    errores_seguidos = errores_seguidos + 1 if r["motivo"] == "error" else 0
                    if errores_seguidos >= max_errores_seguidos:
                        # Cuota agotada: seguir solo sumaría fallas que no son del agente.
                        print(f"Corte: {errores_seguidos} errores seguidos del proveedor.")
                        return registros
                    if pausa_s and len(registros) < total:
                        time.sleep(pausa_s)  # Free tier: no pasar el límite por minuto.
    return registros


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evalúa al agente con un juez y la trayectoria.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--ids", nargs="+", help="Solo estos casos.")
    parser.add_argument("--modos", nargs="+", choices=MODOS, default=["grafo"])
    parser.add_argument("--repeticiones", type=int, default=1, help="Corridas por caso.")
    parser.add_argument("--hoy", default=HOY_GOLDEN, help="Fecha de hoy para el agente.")
    parser.add_argument("--pausa", type=float, default=4.0, help="Segundos entre casos.")
    parser.add_argument("--desde", type=Path, nargs="+", help="Regenera la tabla sin el LLM.")
    parser.add_argument(
        "--prompt-version", type=int, help="Versión de react_agent (por defecto, la activa)."
    )
    parser.add_argument("--etiqueta", help="Nombre de la configuración, para la tabla.")
    args = parser.parse_args(argv)

    if args.desde:
        registros = [r for path in args.desde for r in load_golden(path)]
    else:
        casos = load_golden(args.golden)
        if args.ids:
            casos = [c for c in casos if c["id"] in set(args.ids)]
        EVALS.mkdir(exist_ok=True)
        sufijo = (f"_{args.etiqueta.replace(' ', '-')}" if args.etiqueta else "") + (
            "_parcial" if args.ids else ""
        )
        salidas: set[Path] = set()

        def guardar(r: dict) -> None:
            if args.etiqueta:
                r["etiqueta"] = args.etiqueta
            salida = EVALS / f"agente_{args.hoy}_{r['modo']}_v{r['prompt_version']}{sufijo}.jsonl"
            if salida not in salidas:  # La primera vez la vacía: no mezcla con otra corrida.
                salida.write_text("", encoding="utf-8")
                salidas.add(salida)
            with salida.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        registros = correr_todo(
            casos,
            args.modos,
            args.repeticiones,
            date.fromisoformat(args.hoy),
            args.pausa,
            args.prompt_version,
            guardar=guardar,
        )
        for salida in sorted(salidas):
            print(f"Salidas guardadas en {salida.relative_to(ROOT)}")
        print()
    print(reporte(registros))
    return 0


if __name__ == "__main__":
    sys.exit(main())
