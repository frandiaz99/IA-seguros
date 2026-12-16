"""API web del agente de seguro automotor.

    uv run uvicorn --factory api.app:crear_app --port 8000

| Ruta                   | Sesión      | Qué hace                                                |
|------------------------|-------------|---------------------------------------------------------|
| GET  /health           | no          | Vive el proceso (no llama al LLM)                       |
| GET  /                 | no          | La página: login, pólizas y chat                        |
| GET  /config           | no          | URL y publishable key de Supabase (públicas)            |
| GET  /mis-polizas      | obligatoria | Las pólizas del cliente, una por auto                   |
| POST /chat             | opcional    | Una consulta al agente (grafo con aprobación humana)    |
| GET  /ejecuciones/{id} | obligatoria | El estado de una consulta propia (una denuncia en pausa)|

Quién pregunta lo dice el token verificado (`api/auth.py`), nunca el texto del usuario ni
el LLM. Las denuncias se pausan con `interrupt()` como en la CLI, y las aprueba un operador
con `uv run main.py --reanudar ID --decision si`.
"""

# Sin `from __future__ import annotations`: FastAPI tiene que resolver `Depends(...)` de
# funciones locales de crear_app, y con anotaciones diferidas no las encuentra.
import time
import uuid
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agents.grafo import CHECKPOINTS_PATH, AgenteGrafo, abrir_checkpointer, esperando
from agents.sesion import Sesion, herramientas_de
from api.auth import TokenInvalido, Usuario, VerificadorSupabase, usuario_desde_header
from api.limites import CONSULTAS_ANONIMO, CONSULTAS_USUARIO, LimiteDeUso
from polizas.db import DB_PATH, crear_db, polizas_de

PAGINA = Path(__file__).parent / "static" / "index.html"
TOOL_LOG_PATH = "logs/tools.jsonl"
# La API usa v4 aunque no sea la activa: es la única versión con las reglas de sesión
# (anónimo, varias pólizas, otros ramos). La CLI y las evaluaciones siguen con la activa.
VERSION_PROMPT = 4


class Turno(BaseModel):
    pregunta: str = Field(max_length=1_000)
    respuesta: str = Field(max_length=2_000)


class Consulta(BaseModel):
    pregunta: str = Field(min_length=3, max_length=1_000)
    # Los últimos turnos, para que "la del Gol" responda a una repregunta. Los manda el
    # navegador, así que son datos del usuario: el prompt los trata como dato, no como orden.
    historial: list[Turno] = Field(default_factory=list, max_length=3)


def formatear_historial(turnos: list[Turno]) -> str:
    return "\n".join(f"Cliente: {t.pregunta}\nAsistente: {t.respuesta}" for t in turnos)


def _texto_pausa(espera: dict) -> str:
    args = espera.get("argumentos", {})
    detalle = ", ".join(f"{k}: {args[k]}" for k in ("numero_poliza", "tipo", "fecha") if k in args)
    return (
        "Tu denuncia quedó pendiente de aprobación de un operador: todavía no está "
        f"confirmada ({detalle}). Te avisamos acá cuando la revise."
    )


def crear_app(
    *,
    settings: Any = None,
    cliente_llm: Any = None,
    retriever: Any = None,
    verificador: VerificadorSupabase | None = None,
    db: Path = DB_PATH,
    checkpoints: Path = CHECKPOINTS_PATH,
    limite_anonimo: LimiteDeUso | None = None,
    limite_usuario: LimiteDeUso | None = None,
    tool_log_path: str | None = TOOL_LOG_PATH,
) -> FastAPI:
    """Arma la app. Sin argumentos usa el `.env` y los servicios reales; los tests pasan
    dobles (LLM falso, retriever falso, verificador con una clave local)."""
    if settings is None:
        from core.config import get_settings

        settings = get_settings()
    if cliente_llm is None:
        from core.llm_client import LLMClient

        cliente_llm = LLMClient.from_settings(settings)
    if retriever is None:
        from knowledge.embeddings import make_embedder
        from knowledge.retrieval import Retriever
        from knowledge.store import open_store

        retriever = Retriever(open_store(make_embedder("gemini")), modo="vector")
    if verificador is None and settings.supabase_url:
        verificador = VerificadorSupabase(settings.supabase_url)
    if not db.exists():
        crear_db(db)
    limite_anonimo = limite_anonimo or LimiteDeUso(CONSULTAS_ANONIMO)
    limite_usuario = limite_usuario or LimiteDeUso(CONSULTAS_USUARIO)
    # Una consulta a la vez: el cliente LLM y el checkpointer se comparten entre requests.
    # Para una demo alcanza; con más tráfico, un cliente por request o una cola.
    turno = Lock()
    recursos: dict[str, Any] = {}

    @asynccontextmanager
    async def ciclo_de_vida(_: FastAPI):
        with ExitStack() as stack:
            recursos["checkpointer"] = stack.enter_context(abrir_checkpointer(checkpoints))
            yield

    app = FastAPI(title="Agente de seguro automotor", lifespan=ciclo_de_vida)

    def usuario_actual(
        authorization: Annotated[str | None, Header()] = None,
    ) -> Usuario | None:
        try:
            return usuario_desde_header(authorization, verificador, db)
        except TokenInvalido as e:
            raise HTTPException(401, f"Sesión inválida: {e}. Volvé a iniciar sesión.") from e

    def usuario_obligatorio(
        usuario: Annotated[Usuario | None, Depends(usuario_actual)],
    ) -> Usuario:
        if usuario is None:
            raise HTTPException(401, "Iniciá sesión para ver tus pólizas.")
        return usuario

    def agente(sesion: Sesion) -> AgenteGrafo:
        tools, runner = herramientas_de(sesion, retriever, db, log_path=tool_log_path)
        from agents.react_agent import PROMPTS_DIR
        from prompting import PromptKit

        return AgenteGrafo(
            cliente_llm,
            tools,
            runner=runner,
            checkpointer=recursos["checkpointer"],
            aprobacion=True,
            prompt=PromptKit(PROMPTS_DIR).get("react_agent", VERSION_PROMPT),
        )

    def resumen(ejecucion: str, agente_: AgenteGrafo, resultado=None) -> dict:
        foto = agente_.estado(ejecucion)
        espera = esperando(foto)
        valores = foto.values
        if espera:
            estado, respuesta = "esperando_aprobacion", _texto_pausa(espera)
        elif valores.get("respuesta"):
            estado, respuesta = "respondida", valores["respuesta"]
        else:
            estado = "error"
            respuesta = "No pude terminar la consulta. Probá de nuevo en un rato."
        datos = {"ejecucion": ejecucion, "estado": estado, "respuesta": respuesta}
        if resultado is not None:
            datos["herramientas"] = [p.paso.herramienta for p in resultado.traza]
            datos["costo_usd"] = round(resultado.cost_usd, 6)
        return datos

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def pagina() -> FileResponse:
        return FileResponse(PAGINA)

    @app.get("/config")
    def config() -> dict:
        return {
            "supabase_url": settings.supabase_url,
            "supabase_publishable_key": settings.supabase_publishable_key,
        }

    @app.get("/mis-polizas")
    def mis_polizas(usuario: Annotated[Usuario, Depends(usuario_obligatorio)]) -> dict:
        cliente = usuario.sesion.cliente_id
        polizas = polizas_de(cliente, db) if cliente else []
        return {
            "polizas": [
                {
                    "numero": p["numero"],
                    "vehiculo": f"{p['modelo']} ({p['patente']})",
                    "plan": p["plan_nombre"],
                    "vigente": p["vigente"],
                    "vigencia": f"{p['vigente_desde']} a {p['vigente_hasta']}",
                }
                for p in polizas
            ]
        }

    @app.post("/chat")
    def chat(
        consulta: Consulta,
        request: Request,
        usuario: Annotated[Usuario | None, Depends(usuario_actual)],
    ) -> dict:
        if usuario:
            permitido = limite_usuario.permitir(f"usuario:{usuario.id}")
        else:
            ip = request.client.host if request.client else "desconocida"
            permitido = limite_anonimo.permitir(f"ip:{ip}")
        if not permitido:
            mensaje = "Llegaste al límite de consultas por hora."
            if not usuario:
                mensaje += " Iniciá sesión para tener más."
            raise HTTPException(429, mensaje)
        sesion = usuario.sesion if usuario else Sesion.anonima()
        ejecucion = uuid.uuid4().hex[:12]
        inicio = time.monotonic()
        with turno:
            agente_ = agente(sesion)
            resultado = agente_.run(
                consulta.pregunta,
                formatear_historial(consulta.historial),
                ejecucion=ejecucion,
                sesion=sesion,
            )
            datos = resumen(ejecucion, agente_, resultado)
        datos["segundos"] = round(time.monotonic() - inicio, 1)
        return datos

    @app.get("/ejecuciones/{ejecucion}")
    def ejecucion_(
        ejecucion: str, usuario: Annotated[Usuario, Depends(usuario_obligatorio)]
    ) -> dict:
        with turno:
            agente_ = agente(usuario.sesion)
            valores = agente_.estado(ejecucion).values
            # Una ejecución ajena responde igual que una inexistente. Sin cliente (anónimo o
            # usuario sin pólizas) no hay nada propio que mirar: si no, vería las anónimas.
            cliente = usuario.sesion.cliente_id
            if not cliente or not valores or valores.get("cliente") != cliente:
                raise HTTPException(404, "No encontré esa consulta.")
            return resumen(ejecucion, agente_)

    return app
