"""El agente como grafo de LangGraph: checkpoints, reanudación y aprobación humana. Sin red."""

from __future__ import annotations

import json
from datetime import date

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import main
import tools.seguros as seguros
from agents.grafo import AgenteGrafo, abrir_checkpointer, dibujar
from agents.tools import ToolRunner
from core.errors import PermanentProviderError
from core.fallas import ClienteConFalla
from core.llm_client import LLMClient
from polizas.db import siniestros_de
from tests.conftest import FakeProvider, make_response
from tests.test_herramientas import RetrieverFalso

HOY = date(2026, 11, 24)
DENUNCIA = {
    "numero_poliza": "1003",
    "fecha": "2026-11-23",
    "tipo": "robo",
    "descripcion": "Me robaron el auto de la puerta de casa.",
}
SI = {"aprobada": True, "quien": "operador1", "cuando": "2026-11-24T15:00:00+00:00"}
NO = {"aprobada": False, "quien": "operador1", "cuando": "2026-11-24T15:00:00+00:00"}


def _paso(**campos) -> str:
    base = {"pensamiento": "…", "herramienta": None, "argumentos_json": None, "respuesta": None}
    return json.dumps({**base, **campos})


def usar(herramienta: str, **args) -> str:
    return _paso(
        accion="usar_herramienta", herramienta=herramienta, argumentos_json=json.dumps(args)
    )


def responder(texto: str) -> str:
    return _paso(accion="responder", respuesta=texto)


CONSULTAR = usar("consultar_poliza", numero_poliza="1002")
DENUNCIAR = usar("iniciar_denuncia_siniestro", **DENUNCIA)


@pytest.fixture(autouse=True)
def _hoy_fijo(monkeypatch):
    monkeypatch.setattr(seguros, "hoy", lambda: HOY)


@pytest.fixture
def tools(polizas_db):
    return seguros.herramientas(RetrieverFalso(), polizas_db)


def cliente(guion, logger, fake_sleep) -> tuple[FakeProvider, LLMClient]:
    provider = FakeProvider(
        "fake", [t if isinstance(t, Exception) else make_response(text=t) for t in guion]
    )
    return provider, LLMClient([provider], logger=logger, sleep=fake_sleep)


def agente(client, tools, checkpointer=None, **kwargs) -> AgenteGrafo:
    runner = ToolRunner(tools, request_id="no-se-usa", sleep=lambda s: None)
    return AgenteGrafo(
        client,
        tools,
        runner=runner,
        checkpointer=checkpointer or InMemorySaver(),
        hoy=lambda: HOY,
        **kwargs,
    )


def denuncias(polizas_db) -> list[dict]:
    return [s for s in siniestros_de("1003", polizas_db) if s["fecha"] == "2026-11-23"]


# --- El ciclo --------------------------------------------------------------------------


def test_responde_como_el_react(tools, logger, fake_sleep):
    eventos = []
    _, client = cliente([CONSULTAR, responder("Tu plan es TR.")], logger, fake_sleep)
    grafo = agente(client, tools, on_event=lambda kind, data: eventos.append(kind))

    resultado = grafo.run("¿Qué plan tiene la póliza 1002?")

    assert (resultado.motivo, resultado.respuesta) == ("respuesta", "Tu plan es TR.")
    assert [p.paso.herramienta for p in resultado.traza] == ["consultar_poliza"]
    assert resultado.llamadas == 2
    assert eventos == ["paso", "observacion", "paso", "fin"]


def test_el_segundo_paso_lleva_la_traza_y_la_fecha(tools, logger, fake_sleep):
    provider, client = cliente([CONSULTAR, responder("Listo.")], logger, fake_sleep)

    agente(client, tools).run("Póliza 1002")

    contexto = json.dumps(provider.calls[1]["messages"], ensure_ascii=False)
    assert "Paso 1 · Observación:" in contexto and "2026-11-24" in contexto


def test_corta_por_presupuesto(tools, logger, fake_sleep):
    from agents.budget import AgentBudget

    _, client = cliente([CONSULTAR] * 3, logger, fake_sleep)
    resultado = agente(client, tools, budget=AgentBudget(max_pasos=2)).run("Póliza 1002")
    assert resultado.motivo == "max_pasos" and len(resultado.traza) == 2


def test_no_repite_un_id_de_ejecucion(tools, logger, fake_sleep):
    _, client = cliente([responder("Hola.")], logger, fake_sleep)
    grafo = agente(client, tools)
    grafo.run("Hola", ejecucion="e1")
    with pytest.raises(ValueError, match="ya existe"):
        grafo.run("Hola", ejecucion="e1")


# --- Checkpoints y reanudación -----------------------------------------------------------


def test_se_cae_y_reanuda_sin_repetir_herramientas(tools, logger, fake_sleep, tmp_path):
    db = tmp_path / "checkpoints.db"
    # Proceso 1: la 2.ª llamada al LLM falla (se acabó la cuota). El paso 1 quedó guardado.
    _, base = cliente([CONSULTAR], logger, fake_sleep)
    with abrir_checkpointer(db) as saver:
        caido = agente(ClienteConFalla(base, falla_en=2), tools, saver)
        primero = caido.run("Póliza 1002: ¿me cubren el granizo?", ejecucion="r1")
    assert primero.motivo == "error" and len(primero.traza) == 1

    # Proceso 2: otro cliente, otro agente, el mismo archivo. Sigue desde la última foto.
    provider, client = cliente([responder("No: requiere CA-DA 1.1.")], logger, fake_sleep)
    with abrir_checkpointer(db) as saver:
        resultado = agente(client, tools, saver).reanudar("r1")
    assert resultado.motivo == "respuesta"
    assert [p.paso.herramienta for p in resultado.traza] == ["consultar_poliza"]
    assert len(provider.calls) == 1  # una sola llamada: el paso 1 no se volvió a pedir


def test_reanudar_una_ejecucion_terminada_o_inexistente(tools, logger, fake_sleep):
    _, client = cliente([responder("Hola.")], logger, fake_sleep)
    grafo = agente(client, tools)
    grafo.run("Hola", ejecucion="e1")
    with pytest.raises(ValueError, match="ya terminó"):
        grafo.reanudar("e1")
    with pytest.raises(LookupError):
        grafo.reanudar("no-existe")


def test_si_se_cae_al_escribir_repite_la_misma_accion_sin_duplicar(
    tools, logger, fake_sleep, polizas_db, monkeypatch
):
    """Al menos una vez: si el proceso muere después de escribir y antes de la foto, actuar
    corre otra vez. El request_id vive en el estado, así que la llave es la misma."""

    class Caida(Exception):
        pass

    saver = InMemorySaver()
    _, client = cliente([DENUNCIAR], logger, fake_sleep)
    grafo = agente(client, tools, saver, aprobacion=False)
    original = grafo._ejecutar

    def ejecuta_y_muere(call, request_id):
        original(call, request_id)
        raise Caida

    monkeypatch.setattr(grafo, "_ejecutar", ejecuta_y_muere)
    with pytest.raises(Caida):
        grafo.run("Póliza 1003: ayer me robaron el auto, quiero denunciarlo", ejecucion="c1")
    assert len(denuncias(polizas_db)) == 1

    # Un proceso nuevo (otro agente y otro runner) sobre los mismos checkpoints.
    _, client = cliente([responder("Iniciada.")], logger, fake_sleep)
    resultado = agente(client, tools, saver, aprobacion=False).reanudar("c1")
    [paso] = resultado.traza
    assert paso.observacion["duplicado_evitado"] is True
    assert len(denuncias(polizas_db)) == 1


# --- Aprobación humana ---------------------------------------------------------------------


def test_antes_de_denunciar_se_pausa_sin_escribir(tools, logger, fake_sleep, polizas_db):
    _, client = cliente([DENUNCIAR], logger, fake_sleep)
    grafo = agente(client, tools)

    resultado = grafo.run("Póliza 1003: ayer me robaron el auto", ejecucion="d1")

    assert resultado.motivo == "aprobacion" and resultado.respuesta is None
    assert denuncias(polizas_db) == []
    foto = grafo.estado("d1")
    assert foto.next == ("actuar",)
    assert foto.tasks[0].interrupts[0].value == {
        "herramienta": "iniciar_denuncia_siniestro",
        "argumentos": DENUNCIA,
    }


def test_aprobada_desde_otro_proceso_escribe_y_deja_registro(
    tools, logger, fake_sleep, polizas_db, tmp_path
):
    db = tmp_path / "checkpoints.db"
    _, client = cliente([DENUNCIAR], logger, fake_sleep)
    with abrir_checkpointer(db) as saver:
        agente(client, tools, saver).run("Póliza 1003: ayer me robaron el auto", ejecucion="d1")

    _, client = cliente([responder("Tu denuncia quedó iniciada.")], logger, fake_sleep)
    with abrir_checkpointer(db) as saver:
        grafo = agente(client, tools, saver)
        resultado = grafo.reanudar("d1", SI)
        pasos = grafo.estado("d1").values["pasos"]

    assert resultado.motivo == "respuesta"
    assert len(denuncias(polizas_db)) == 1
    assert pasos[0]["aprobacion"] == SI  # quién, cuándo y qué decidió


def test_rechazada_no_escribe_y_el_modelo_lo_explica(tools, logger, fake_sleep, polizas_db):
    provider, client = cliente(
        [DENUNCIAR, responder("La denuncia no se hizo.")], logger, fake_sleep
    )
    grafo = agente(client, tools)
    grafo.run("Póliza 1003: ayer me robaron el auto", ejecucion="d2")

    resultado = grafo.reanudar("d2", NO)

    assert resultado.motivo == "respuesta"
    assert denuncias(polizas_db) == []
    assert resultado.traza[0].observacion["error"]["tipo"] == "permiso"
    assert "rechazó" in json.dumps(provider.calls[1]["messages"], ensure_ascii=False)


def test_la_pausa_exige_una_decision(tools, logger, fake_sleep):
    _, client = cliente([DENUNCIAR], logger, fake_sleep)
    grafo = agente(client, tools)
    grafo.run("Póliza 1003: ayer me robaron el auto", ejecucion="d3")
    with pytest.raises(ValueError, match="--decision"):
        grafo.reanudar("d3")


def test_una_decision_sin_pausa_es_un_error(tools, logger, fake_sleep, tmp_path):
    db = tmp_path / "checkpoints.db"
    _, base = cliente([CONSULTAR], logger, fake_sleep)
    with abrir_checkpointer(db) as saver:
        agente(ClienteConFalla(base, falla_en=2), tools, saver).run("Póliza 1002", ejecucion="r2")
        with pytest.raises(ValueError, match="no espera"):
            agente(base, tools, saver).reanudar("r2", SI)


def test_las_lecturas_no_piden_aprobacion(tools, logger, fake_sleep):
    _, client = cliente([CONSULTAR, responder("Listo.")], logger, fake_sleep)
    assert agente(client, tools).run("Póliza 1002").motivo == "respuesta"


def test_sin_aprobacion_la_denuncia_corre_directo(tools, logger, fake_sleep, polizas_db):
    _, client = cliente([DENUNCIAR, responder("Iniciada.")], logger, fake_sleep)
    resultado = agente(client, tools, aprobacion=False).run("Póliza 1003: me robaron el auto")
    assert resultado.motivo == "respuesta" and len(denuncias(polizas_db)) == 1
    assert resultado.traza[0].observacion["estado"] == "pendiente de aprobación"


# --- CLI ---------------------------------------------------------------------------------------


def test_dibujar_muestra_los_dos_nodos():
    mermaid = dibujar()
    assert "decidir" in mermaid and "actuar" in mermaid


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--reanudar", "d1", "una pregunta"],
        ["--decision", "si", "una pregunta"],
        ["--agent", "react", "--reanudar", "d1"],
    ],
)
def test_la_cli_rechaza_combinaciones_sin_sentido(argv):
    with pytest.raises(SystemExit):
        main.parse_args(argv)


def test_la_cli_pausa_con_codigo_3_y_aprueba(
    tools, logger, fake_sleep, polizas_db, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)  # var/checkpoints.db y logs/ quedan en tmp_path
    _, client = cliente([DENUNCIAR], logger, fake_sleep)
    args = main.parse_args(["--ejecucion", "d1", "Póliza 1003: ayer me robaron el auto"])
    assert main.run_agent(args, client, tools) == main.SALIDA_PAUSA
    assert "--reanudar d1 --decision si" in capsys.readouterr().out

    _, client = cliente([responder("Iniciada.")], logger, fake_sleep)
    args = main.parse_args(["--reanudar", "d1", "--decision", "si"])
    assert main.run_agent(args, client, tools) == 0
    assert len(denuncias(polizas_db)) == 1


def test_el_proveedor_caido_deja_la_ejecucion_guardada(
    tools, logger, fake_sleep, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    caida = PermanentProviderError("fake", "sin cuota")
    _, client = cliente([CONSULTAR, caida], logger, fake_sleep)
    args = main.parse_args(["--ejecucion", "r1", "Póliza 1002"])
    assert main.run_agent(args, client, tools) == 1
    assert "--reanudar r1" in capsys.readouterr().out
