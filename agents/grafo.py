"""El agente de seguros como grafo de LangGraph, con checkpoints y aprobación humana.

El mismo ciclo ReAct de `agents/react_agent.py`, escrito como grafo (Clase 11): un estado,
dos nodos y una arista condicional.

    START → decidir ─┬→ actuar → decidir
                     └→ END (respondió, se acabó el presupuesto o hubo un error)

- **Checkpoints.** Con un checkpointer, LangGraph guarda una foto del estado al terminar cada
  nodo, separada por `thread_id` (el id de la ejecución). Si el proveedor se cae, la
  ejecución queda guardada y `reanudar()` sigue desde la última foto, sin repetir las
  herramientas que ya corrieron.
- **Decidir y actuar separados.** La acción que eligió el LLM queda guardada antes de
  ejecutarse. Si el proceso muere al escribir, se repite la misma acción con el mismo
  `request_id`, y la llave de idempotencia de la denuncia evita el duplicado.
- **Aprobación humana (Clase 12).** Con `aprobacion=True`, antes de cada herramienta de
  escritura (`iniciar_denuncia_siniestro`), `actuar` se pausa con `interrupt()`. El proceso
  termina sin perder nada. Otra persona, desde otra terminal o al día siguiente, sigue con
  `reanudar(id, decision)`. La decisión queda en el paso: quién, cuándo y qué decidió.
- **Sesión (API web).** Con `run(..., sesion=)`, las pólizas del cliente y el texto de
  sesión del prompt viajan en el estado. Así, aunque la apruebe un operador desde la CLI
  (con herramientas sin filtro), una acción sobre una póliza ajena se frena antes de pausar.

Reglas de `interrupt()`: al reanudar, `actuar` vuelve a correr desde su primera línea, así
que antes del `interrupt()` no hay efectos. Tampoco va envuelto en un `try/except`, porque
pausa lanzando una excepción interna.
"""

from __future__ import annotations

import json
import operator
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agents.budget import AgentBudget
from agents.react_agent import COMPANY, PROMPTS_DIR, AgentStep, EventHandler, describe_tools
from agents.react_agent import format_trace as _format_trace
from agents.sesion import Sesion
from agents.tools import POLITICAS, SIN_POLITICA, rechazo
from agents.trace import AgentResult, TraceStep
from contracts.structured_output import StructuredOutputError, generate_structured
from contracts.tool_loop import execute_tool
from contracts.tool_schemas import tool_error
from core.errors import AllProvidersFailedError
from prompting import PromptKit

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import StateSnapshot

    from agents.tools import ToolRunner
    from contracts.tool_schemas import ToolSpec
    from core.llm_client import LLMClient
    from prompting import Prompt

CHECKPOINTS_PATH = Path("var") / "checkpoints.db"


class Estado(TypedDict):
    pregunta: str
    historial: str
    hoy: str  # la fecha de la pregunta: al reanudar otro día, "ayer" sigue siendo el mismo día
    request_id: str  # la llave de idempotencia de las escrituras vive en el estado
    aprobacion: bool  # la política viaja con la ejecución: sigue igual al reanudar
    pasos: Annotated[list[dict], operator.add]  # cada nodo agrega pasos; no reemplaza la lista
    pendiente: dict | None  # la acción que decidió el LLM y que `actuar` todavía no ejecuta
    respuesta: str | None
    motivo: str | None
    sesion: str  # el texto de sesión del prompt ("" en la CLI y las evaluaciones)
    polizas: list[str] | None  # las pólizas que puede tocar; None: sin filtro (CLI, evals)
    cliente: str | None  # de quién es la ejecución (API web): solo él puede ver su estado


def paso_a_dict(step: TraceStep) -> dict:
    return {
        "paso": step.paso.model_dump(),
        "observacion": step.observacion,
        "tokens": step.tokens,
        "cost_usd": step.cost_usd,
        "latency_ms": step.latency_ms,
    }


def dict_a_paso(data: dict) -> TraceStep:
    return TraceStep(
        paso=AgentStep.model_validate(data["paso"]),
        observacion=data["observacion"],
        tokens=data["tokens"],
        cost_usd=data["cost_usd"],
        latency_ms=data["latency_ms"],
    )


@contextmanager
def abrir_checkpointer(path: Path = CHECKPOINTS_PATH) -> Iterator[SqliteSaver]:
    """Checkpoints en SQLite: sobreviven al proceso, a diferencia de InMemorySaver."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(path)) as saver:
        yield saver


def esperando(foto: StateSnapshot) -> dict | None:
    """Lo que espera aprobación en una ejecución en pausa (lo que se pasó a interrupt())."""
    for tarea in foto.tasks:
        for pausa in tarea.interrupts:
            return pausa.value
    return None


class AgenteGrafo:
    def __init__(
        self,
        client: LLMClient,
        tools: list[ToolSpec],
        *,
        budget: AgentBudget | None = None,
        prompt: Prompt | None = None,
        runner: ToolRunner | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        aprobacion: bool = True,
        clock: Callable[[], float] = time.monotonic,
        hoy: Callable[[], date] = date.today,
        on_event: EventHandler | None = None,
    ) -> None:
        self.client = client
        self.tools = list(tools)
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.budget = budget or AgentBudget()
        self.prompt = prompt or PromptKit(PROMPTS_DIR).get("react_agent")
        self.runner = runner
        self.aprobacion = aprobacion  # con True, cada escritura espera a una persona
        self.clock = clock
        self.hoy = hoy
        self.on_event = on_event
        # Sin checkpointer, uno en memoria: el estado vive mientras viva el proceso.
        self.grafo = self._construir().compile(checkpointer=checkpointer or InMemorySaver())
        self.ejecucion = ""
        self._inicio = 0.0

    def _construir(self) -> StateGraph:
        grafo = StateGraph(Estado)
        grafo.add_node("decidir", self._decidir)
        grafo.add_node("actuar", self._actuar)
        grafo.add_edge(START, "decidir")
        grafo.add_conditional_edges("decidir", self._siguiente, ["actuar", END])
        grafo.add_edge("actuar", "decidir")
        return grafo

    def _emit(self, kind: str, **data: Any) -> None:
        if self.on_event:
            self.on_event(kind, data)

    # --- Nodos ---------------------------------------------------------------------------

    def _decidir(self, estado: Estado) -> dict:
        """Revisa el presupuesto y le pide al LLM el siguiente paso."""
        pasos = estado["pasos"]
        motivo = self.budget.exhausted_totals(
            len(pasos),
            sum(p["tokens"] for p in pasos),
            sum(p["cost_usd"] for p in pasos),
            self.clock() - self._inicio,
        )
        if motivo:
            return {"motivo": motivo}
        n = len(pasos) + 1
        mensajes = self.prompt.render(
            company=COMPANY,
            tools=describe_tools(self.tools),
            pregunta=estado["pregunta"],
            traza=_format_trace([dict_a_paso(p) for p in pasos]),
            historial=estado["historial"],
            hoy=estado["hoy"],
            sesion=estado.get("sesion", ""),  # get: checkpoints de antes de la sesión
        )
        log_extra = {
            "prompt_name": self.prompt.name,
            "prompt_version": self.prompt.version,
            "agent_kind": "grafo",
            "agent_run_id": self.ejecucion,
            "agent_step": n,
        }
        with self.client.track() as uso:
            paso = generate_structured(
                self.client, mensajes, AgentStep, log_extra=log_extra, **self.prompt.model_params
            )
        self._emit("paso", n=n, paso=paso)
        if paso.accion == "responder":
            return {"respuesta": paso.respuesta, "motivo": "respuesta"}
        pendiente = {
            "paso": paso.model_dump(),
            "tokens": uso.tokens,
            "cost_usd": uso.cost_usd,
            "latency_ms": uso.latency_ms,
        }
        return {"pendiente": pendiente}

    def _actuar(self, estado: Estado) -> dict:
        """Ejecuta la herramienta que eligió `decidir`. Antes de una escritura, pide aprobación."""
        pendiente = estado["pendiente"]
        n = len(estado["pasos"]) + 1
        call = AgentStep.model_validate(pendiente["paso"]).as_tool_call(f"paso-{n}")
        aprobacion = None
        ajena = _poliza_ajena(call.arguments, estado.get("polizas"))
        if ajena:
            # Sin efectos: se resuelve antes de pausar, y no llega a pedir aprobación.
            observacion = tool_error(
                "negocio",
                f"La póliza {ajena} no está entre las pólizas del cliente",
                sugerencia="Usá listar_mis_polizas para ver cuáles tiene, o pedile que confirme.",
            )
        elif estado["aprobacion"] and self._escribe(call.name):
            pregunta = {"herramienta": call.name, "argumentos": _argumentos(call.arguments)}
            # Acá se pausa la ejecución. Al reanudar, este nodo corre otra vez desde arriba e
            # interrupt() regresa la decisión: por eso no hay efectos antes de esta línea.
            aprobacion = interrupt(pregunta)
            if aprobacion["aprobada"]:
                observacion = self._ejecutar(call, estado["request_id"])
            else:
                observacion = rechazo(call.name)
        else:
            observacion = self._ejecutar(call, estado["request_id"])
        self._emit("observacion", n=n, observacion=observacion)
        # Auditoría: si hubo aprobación, el paso guarda quién decidió, cuándo y qué.
        paso = {**pendiente, "observacion": observacion, "aprobacion": aprobacion}
        return {"pasos": [paso], "pendiente": None}

    def _siguiente(self, estado: Estado) -> str:
        """La arista condicional: si hay una acción pendiente, a `actuar`; si no, se termina."""
        return "actuar" if estado["pendiente"] else END

    def _escribe(self, nombre: str) -> bool:
        politica = self.runner.politica(nombre) if self.runner else POLITICAS.get(nombre)
        return (politica or SIN_POLITICA).permiso == "escritura"

    def _ejecutar(self, call, request_id: str) -> dict:
        if self.runner and call.name in self.tools_by_name:
            self.runner.request_id = request_id  # el mismo al reanudar: no duplica
            message = self.runner.execute(call)
        else:
            message = execute_tool(call, self.tools_by_name)
        return json.loads(message["content"])

    # --- Ejecuciones ---------------------------------------------------------------------

    def _config(self) -> dict:
        return {"configurable": {"thread_id": self.ejecucion}}

    def estado(self, ejecucion: str) -> StateSnapshot:
        self.ejecucion = ejecucion
        return self.grafo.get_state(self._config())

    def run(
        self,
        pregunta: str,
        historial: str = "",
        *,
        ejecucion: str | None = None,
        sesion: Sesion | None = None,
    ) -> AgentResult:
        """Una ejecución nueva. `ejecucion` es su thread_id en el checkpointer. Sin
        `sesion` (CLI, evaluaciones) no hay filtro de pólizas ni texto de sesión."""
        self.ejecucion = ejecucion or uuid.uuid4().hex[:8]
        if self.grafo.get_state(self._config()).values:
            raise ValueError(
                f"ya existe la ejecución {self.ejecucion}; usá --reanudar {self.ejecucion} o "
                "elegí otro id."
            )
        entrada: Estado = {
            "pregunta": pregunta,
            "historial": historial,
            "hoy": self.hoy().isoformat(),
            "request_id": uuid.uuid4().hex,
            "aprobacion": self.aprobacion,
            "pasos": [],
            "pendiente": None,
            "respuesta": None,
            "motivo": None,
            "sesion": sesion.contexto() if sesion else "",
            "polizas": list(sesion.polizas) if sesion else None,
            "cliente": sesion.cliente_id if sesion else None,
        }
        return self._invocar(entrada)

    def reanudar(self, ejecucion: str, decision: dict | None = None) -> AgentResult:
        """Sigue desde el último checkpoint. Si espera una aprobación, con la `decision`."""
        foto = self.estado(ejecucion)
        if not foto.values:
            raise LookupError(f"no hay una ejecución {ejecucion} en el checkpointer.")
        if not foto.next:
            raise ValueError(f"la ejecución {ejecucion} ya terminó ({foto.values['motivo']}).")
        espera = esperando(foto)
        if espera and decision is None:
            raise ValueError(
                f"la ejecución {ejecucion} espera que apruebes {espera['herramienta']}: "
                "usá --decision si o --decision no."
            )
        if decision is not None and not espera:
            raise ValueError(f"la ejecución {ejecucion} no espera ninguna aprobación.")
        self._emit("reanudada", pasos=len(foto.values["pasos"]))
        return self._invocar(Command(resume=decision) if decision else None)

    def _invocar(self, entrada: dict | Command | None) -> AgentResult:
        self._inicio = self.clock()
        with self.client.track() as total:
            try:
                self.grafo.invoke(entrada, self._config(), durability="sync")
            except (StructuredOutputError, AllProvidersFailedError):
                pass  # El último checkpoint queda guardado: reanudar() sigue desde ahí.
        foto = self.grafo.get_state(self._config())
        valores = foto.values
        espera = esperando(foto)
        if espera:
            self._emit("pausa", **espera)
        result = AgentResult(
            respuesta=valores["respuesta"],
            traza=[dict_a_paso(p) for p in valores["pasos"]],
            motivo=valores["motivo"] or ("aprobacion" if espera else "error"),
            llamadas=total.calls,
            tokens=total.tokens,
            cost_usd=total.cost_usd,
            latency_ms=total.latency_ms,
        )
        if total.calls and self.client.last_request_id:
            self.client.logger.annotate(self.client.last_request_id, stop_reason=result.motivo)
        self._emit("fin", resultado=result)
        return result


def _poliza_ajena(argumentos: str | None, polizas: list[str] | None) -> str | None:
    """El número de póliza de la acción si no es del cliente de la sesión, o None."""
    if polizas is None:
        return None
    numero = _argumentos(argumentos).get("numero_poliza")
    return numero if numero and numero not in polizas else None


def _argumentos(texto: str | None) -> dict:
    try:
        return json.loads(texto or "{}")
    except json.JSONDecodeError:
        return {"_texto": texto}


def dibujar() -> str:
    """El grafo en Mermaid, sin llamar al LLM (se puede pegar en mermaid.live)."""
    return AgenteGrafo(None, []).grafo.get_graph().draw_mermaid()
