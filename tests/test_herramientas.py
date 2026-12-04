"""Herramientas, política y agente ReAct, sin red: retriever y proveedor falsos."""

from __future__ import annotations

import json
from datetime import date

import pytest

import tools.seguros as seguros
from agents.react_agent import ReActAgent
from agents.tools import ToolRunner
from core.llm_client import LLMClient, ToolCall
from knowledge.lexical import matches
from knowledge.store import Hit
from tests.conftest import FakeProvider, make_response

HOY = date(2026, 11, 24)


class RetrieverFalso:
    def __init__(self) -> None:
        self.hits = [
            Hit(
                "c0",
                "Granizo en daños parciales…",
                {"familia": "CA-DA", "codigo": "CA-DA 1.1", "seccion": "GRANIZO", "pagina": 29},
                0.1,
            ),
            Hit(
                "c1",
                "Daño total: 80%…",
                {"familia": "CG-DA", "codigo": "CG-DA 4.2", "seccion": "DAÑO TOTAL", "pagina": 12},
                0.2,
            ),
        ]

    def search(self, pregunta, k=5, where=None):
        return [h for h in self.hits if matches(h.metadatos, where)][:k]


@pytest.fixture(autouse=True)
def _hoy_fijo(monkeypatch):
    monkeypatch.setattr(seguros, "hoy", lambda: HOY)


@pytest.fixture
def runner(polizas_db):
    tools = seguros.herramientas(RetrieverFalso(), polizas_db)
    return ToolRunner(tools, rol="asegurado", request_id="req-1", sleep=lambda s: None)


def call(runner: ToolRunner, name: str, **args) -> dict:
    return runner.call(name, args)


def test_consultar_poliza_and_unknown_policy(runner):
    p = call(runner, "consultar_poliza", numero_poliza="1003")
    assert p["plan"].startswith("TC") and p["clausulas_adicionales"] == ["CA-DA 1.1", "CA-DI 7.1"]
    assert p["vigente"] is True
    error = call(runner, "consultar_poliza", numero_poliza="9999")["error"]
    assert error["tipo"] == "negocio"


def test_invalid_policy_number_is_rejected_by_the_contract(runner):
    error = call(runner, "consultar_poliza", numero_poliza="12")["error"]
    assert error["tipo"] == "validacion" and error["reintentable"] is True


def test_buscar_condiciones_marks_clauses_outside_the_plan(runner):
    r = call(runner, "buscar_condiciones", consulta="granizo techo", numero_poliza="1002")
    refs = [x["ref"] for x in r["resultados"]]
    assert refs[0].startswith("CG-DA 4.2")
    assert refs[1].startswith("CA-DA 1.1") and "NO INCLUIDA" in refs[1]


def test_estado_siniestro_lists_claims(runner):
    r = call(runner, "estado_siniestro", numero_poliza="1003")
    assert [s["numero"] for s in r["siniestros"]] == ["S-2001"]


def test_denuncia_is_pending_and_idempotent(runner, polizas_db):
    args = {
        "numero_poliza": "1002",
        "fecha": "2026-11-23",
        "tipo": "robo",
        "descripcion": "Me robaron el auto de la puerta de casa.",
    }
    primera = call(runner, "iniciar_denuncia_siniestro", **args)
    assert primera["estado"] == "pendiente de aprobación" and not primera["duplicado_evitado"]
    # Reintento del mismo pedido (otro runner, mismo request_id): no duplica.
    otro = ToolRunner(seguros.herramientas(RetrieverFalso(), polizas_db), request_id="req-1")
    segunda = otro.call("iniciar_denuncia_siniestro", args)
    assert segunda["numero"] == primera["numero"] and segunda["duplicado_evitado"]


def test_denuncia_for_an_existing_claim_is_not_duplicated(runner):
    """Caso s26 del golden: la 1004 ya tiene la denuncia S-2002 del choque de hoy."""
    r = call(
        runner,
        "iniciar_denuncia_siniestro",
        numero_poliza="1004",
        fecha="2026-11-24",
        tipo="choque",
        descripcion="Me chocaron de atrás en un semáforo.",
    )
    assert r["numero"] == "S-2002" and r["duplicado_evitado"]


def test_denuncia_on_expired_policy_is_refused(runner):
    """Caso s23 del golden: la 1006 venció el 31/10/2026."""
    r = call(
        runner,
        "iniciar_denuncia_siniestro",
        numero_poliza="1006",
        fecha="2026-11-23",
        tipo="robo",
        descripcion="Anoche me robaron el auto.",
    )
    assert r["error"]["tipo"] == "negocio" and "no está vigente" in r["error"]["mensaje"]


def test_read_only_role_cannot_start_a_denuncia(polizas_db):
    tools = seguros.herramientas(RetrieverFalso(), polizas_db)
    solo_lectura = ToolRunner(tools, rol="lectura")
    r = solo_lectura.call(
        "iniciar_denuncia_siniestro",
        {"numero_poliza": "1002", "fecha": "2026-11-23", "tipo": "robo", "descripcion": "x" * 12},
    )
    assert r["error"]["tipo"] == "permiso"


def test_only_one_denuncia_per_run(runner):
    args = {"numero_poliza": "1003", "fecha": "2026-11-20", "tipo": "cristales"}
    call(runner, "iniciar_denuncia_siniestro", **args, descripcion="Se rajó el parabrisas.")
    r = call(runner, "iniciar_denuncia_siniestro", **args, descripcion="Otra vez lo mismo, dale.")
    assert r["error"]["tipo"] == "limite"


def _paso(**campos) -> str:
    base = {"pensamiento": "…", "herramienta": None, "argumentos_json": None, "respuesta": None}
    return json.dumps({**base, **campos})


def test_react_agent_uses_tools_and_stops_with_an_answer(runner, logger, fake_sleep):
    guion = [
        _paso(
            accion="usar_herramienta",
            herramienta="consultar_poliza",
            argumentos_json='{"numero_poliza": "1002"}',
        ),
        _paso(
            accion="usar_herramienta",
            herramienta="buscar_condiciones",
            argumentos_json='{"consulta": "granizo", "numero_poliza": "1002"}',
        ),
        _paso(accion="responder", respuesta="No está cubierto: requiere CA-DA 1.1 [2]."),
    ]
    provider = FakeProvider("fake", [make_response(text=t) for t in guion])
    client = LLMClient([provider], logger=logger, sleep=fake_sleep)
    agent = ReActAgent(client, list(runner.tools.values()), runner=runner)
    resultado = agent.run("Tengo la póliza 1002 y el granizo me abolló el techo")
    assert resultado.motivo == "respuesta"
    assert [s.paso.herramienta for s in resultado.traza] == [
        "consultar_poliza",
        "buscar_condiciones",
    ]
    assert "CA-DA 1.1" in resultado.respuesta


def test_react_agent_stops_at_max_steps(runner, logger, fake_sleep):
    from agents.budget import AgentBudget

    paso = _paso(
        accion="usar_herramienta",
        herramienta="consultar_poliza",
        argumentos_json='{"numero_poliza": "1001"}',
    )
    provider = FakeProvider("fake", [make_response(text=paso) for _ in range(5)])
    client = LLMClient([provider], logger=logger, sleep=fake_sleep)
    agent = ReActAgent(
        client, list(runner.tools.values()), runner=runner, budget=AgentBudget(max_pasos=2)
    )
    assert agent.run("Póliza 1001").motivo == "max_pasos"


def test_tool_call_dataclass_is_what_the_runner_expects(runner):
    msg = runner.execute(ToolCall("x", "consultar_poliza", '{"numero_poliza": "1001"}'))
    assert msg["role"] == "tool" and json.loads(msg["content"])["numero"] == "1001"


def test_una_clausula_entera_llega_sin_recortar():
    """Regresión: con 900 caracteres, las exclusiones del final de CG-RH 2.1 (equipos de
    sonido, tazas, espejos) y de CG-RC 2.1 (exceso de velocidad) no llegaban al agente, y
    respondía "cubierto" citando la cláusula. El chunk más largo mide 1.599 caracteres."""
    texto = "x" * 1_590 + " sonido."
    assert seguros._recortar(texto) == texto
