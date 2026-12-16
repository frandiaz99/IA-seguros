"""Sesión de la API web: roles, pólizas permitidas y el freno en el grafo. Sin red."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import tools.seguros as seguros
from agents.grafo import AgenteGrafo
from agents.sesion import Sesion, herramientas_de
from core.llm_client import LLMClient
from tests.conftest import FakeProvider, make_response
from tests.test_herramientas import HOY, RetrieverFalso, _paso

AJENA = "La póliza {} no está entre las pólizas del cliente"


@pytest.fixture(autouse=True)
def _hoy_fijo(monkeypatch):
    monkeypatch.setattr(seguros, "hoy", lambda: HOY)


def test_sesion_de_cliente_trae_sus_polizas(polizas_db):
    c1 = Sesion.de_cliente("c1", polizas_db)
    assert c1.polizas == ("1002", "1004") and c1.rol == "asegurado"
    assert "2 pólizas" in c1.contexto()
    assert Sesion.anonima().rol == "anonimo" and "NO inició sesión" in Sesion.anonima().contexto()


def test_anonimo_solo_ve_las_condiciones_generales(polizas_db):
    tools, runner = herramientas_de(Sesion.anonima(), RetrieverFalso(), polizas_db)
    assert [t.name for t in tools] == ["buscar_condiciones"]
    # Aunque el modelo la pida igual, el runner la frena: son dos capas.
    r = runner.call("consultar_poliza", {"numero_poliza": "1002"})
    assert r["error"]["tipo"] == "permiso"
    r = runner.call("buscar_condiciones", {"consulta": "granizo", "numero_poliza": "1002"})
    assert (
        "Sin una sesión" in r["error"]["mensaje"] and "iniciar sesión" in r["error"]["sugerencia"]
    )
    assert runner.call("buscar_condiciones", {"consulta": "granizo"})["resultados"]


def test_poliza_ajena_e_inexistente_responden_igual(polizas_db):
    _, runner = herramientas_de(Sesion.de_cliente("c1", polizas_db), RetrieverFalso(), polizas_db)
    ajena = runner.call("consultar_poliza", {"numero_poliza": "1005"})  # es de c2
    inexistente = runner.call("consultar_poliza", {"numero_poliza": "9999"})
    assert ajena["error"]["mensaje"] == AJENA.format("1005")
    assert inexistente["error"]["mensaje"] == AJENA.format("9999")
    assert runner.call("consultar_poliza", {"numero_poliza": "1002"})["plan"].startswith("TC")


def test_listar_mis_polizas_nombra_cada_auto(polizas_db):
    tools, runner = herramientas_de(
        Sesion.de_cliente("c1", polizas_db), RetrieverFalso(), polizas_db
    )
    assert "listar_mis_polizas" in [t.name for t in tools]
    polizas = runner.call("listar_mis_polizas", {})["polizas"]
    assert [p["numero"] for p in polizas] == ["1002", "1004"]
    assert "Gol" in polizas[0]["vehiculo"] and "Hilux" in polizas[1]["vehiculo"]


def test_sin_sesion_no_hay_filtro_ni_listar(polizas_db):
    """La CLI y las evaluaciones: como antes."""
    tools, runner = herramientas_de(None, RetrieverFalso(), polizas_db)
    assert "listar_mis_polizas" not in [t.name for t in tools]
    assert runner.call("consultar_poliza", {"numero_poliza": "1005"})["numero"] == "1005"


def test_el_grafo_frena_una_denuncia_ajena_antes_de_pausar(polizas_db, logger, fake_sleep):
    """Aunque el operador la apruebe desde la CLI (sin filtro), la póliza ajena no llega a
    pedir aprobación: la sesión viaja en el estado de la ejecución."""
    guion = [
        _paso(
            accion="usar_herramienta",
            herramienta="iniciar_denuncia_siniestro",
            argumentos_json='{"numero_poliza": "1005", "fecha": "2026-11-20", "tipo": "robo",'
            ' "descripcion": "Me robaron el auto anoche."}',
        ),
        _paso(accion="responder", respuesta="Esa póliza no es tuya."),
    ]
    provider = FakeProvider("fake", [make_response(text=t) for t in guion])
    client = LLMClient([provider], logger=logger, sleep=fake_sleep)
    sesion = Sesion.de_cliente("c1", polizas_db)
    # Herramientas SIN filtro, como las arma la CLI al reanudar: el freno es del grafo.
    tools, runner = herramientas_de(None, RetrieverFalso(), polizas_db)
    agente = AgenteGrafo(client, tools, runner=runner, checkpointer=InMemorySaver())
    resultado = agente.run("Denunciá el robo de la 1005", ejecucion="e1", sesion=sesion)
    assert resultado.motivo == "respuesta"
    assert resultado.traza[0].observacion["error"]["mensaje"] == AJENA.format("1005")
    assert agente.estado("e1").values["cliente"] == "c1"
