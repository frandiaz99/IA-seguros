"""Evaluación del agente completo: juez, trayectoria y runner. Sin red."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from agents.react_agent import AgentStep
from agents.trace import AgentResult, TraceStep
from core.llm_client import LLMClient
from evaluacion.juez import Veredicto, juzgar
from evaluacion.trayectoria import comparar, esperadas
from scripts import evaluar
from scripts.eval_herramientas import DEFAULT_GOLDEN, load_golden
from tests.conftest import FakeProvider, make_response

CASO = {
    "id": "s12",
    "pregunta": "Me abrieron el auto y se llevaron el estéreo, ¿entra en el seguro?",
    "herramienta_esperada": None,
    "hechos": ["El robo del estéreo no está cubierto", "Los equipos de sonido están excluidos"],
}


def veredicto_json(cubiertos: list[bool], contradice: bool = False) -> str:
    return json.dumps({"hechos_cubiertos": cubiertos, "contradice": contradice, "razon": "…"})


def juez_client(textos: list[str], logger, fake_sleep) -> tuple[FakeProvider, LLMClient]:
    provider = FakeProvider("fake", [make_response(text=t) for t in textos])
    return provider, LLMClient([provider], logger=logger, sleep=fake_sleep)


def resultado(herramientas: list[str], respuesta: str | None = "No, está excluido.") -> AgentResult:
    traza = [
        TraceStep(
            paso=AgentStep(
                pensamiento="…",
                accion="usar_herramienta",
                herramienta=h,
                argumentos_json="{}",
                respuesta=None,
            ),
            observacion={"resultados": []},
            tokens=100,
            cost_usd=0.001,
            latency_ms=10.0,
        )
        for h in herramientas
    ]
    return AgentResult(
        respuesta=respuesta,
        traza=traza,
        motivo="respuesta" if respuesta else "max_pasos",
        llamadas=len(herramientas) + 1,
        tokens=500,
        cost_usd=0.002,
        latency_ms=1000.0,
    )


# --- El golden -----------------------------------------------------------------------------


def test_cada_caso_del_golden_tiene_hechos():
    casos = load_golden(DEFAULT_GOLDEN)
    assert len(casos) == 34  # 31 + 3 de la sesión de la API web (s32–s34)
    assert all(c["hechos"] and all(h.strip() for h in c["hechos"]) for c in casos)


# --- El juez -------------------------------------------------------------------------------


def test_correcta_la_decide_el_codigo():
    assert Veredicto(hechos_cubiertos=[True, True], contradice=False, razon="").correcta
    assert not Veredicto(hechos_cubiertos=[True, False], contradice=False, razon="").correcta
    assert not Veredicto(hechos_cubiertos=[True, True], contradice=True, razon="").correcta


def test_el_veredicto_trae_un_valor_por_hecho():
    with pytest.raises(ValidationError, match="2 valores"):
        Veredicto.model_validate(
            {"hechos_cubiertos": [True], "contradice": False, "razon": ""},
            context={"hechos": 2},
        )


def test_juzgar_pide_un_valor_por_hecho_y_repara(logger, fake_sleep):
    # El primer intento trae un solo valor para dos hechos: se repara con otra llamada.
    provider, client = juez_client(
        [veredicto_json([True]), veredicto_json([True, True])], logger, fake_sleep
    )
    v = juzgar(client, CASO["pregunta"], "No, está excluido.", CASO["hechos"])
    assert v.correcta and len(provider.calls) == 2
    mensaje = json.dumps(provider.calls[0]["messages"], ensure_ascii=False)
    assert "1. El robo del estéreo no está cubierto" in mensaje


def test_sin_respuesta_no_llama_al_juez(logger, fake_sleep):
    provider, client = juez_client([], logger, fake_sleep)
    v = juzgar(client, "¿?", None, ["a", "b"])
    assert v.hechos_cubiertos == [False, False] and not v.correcta
    assert provider.calls == []


# --- La trayectoria ---------------------------------------------------------------------------


def test_trayectoria_esperada_segun_el_caso():
    assert esperadas({"herramienta_esperada": "estado_siniestro"}) == ["estado_siniestro"]
    assert esperadas({"herramienta_esperada": None}) == ["buscar_condiciones"]
    assert esperadas({"herramienta_esperada": None, "fuera_de_corpus": True}) == []


def test_comparar_trayectorias():
    t = comparar(["consultar_poliza"], ["consultar_poliza", "buscar_condiciones"])
    assert (t.exacta, t.ordenada, t.precision, t.recall) == (False, True, 0.5, 1.0)
    t = comparar(["buscar_condiciones"], [])
    assert (t.ordenada, t.precision, t.recall) == (False, 0.0, 0.0)
    t = comparar([], [])  # fuera de alcance, sin herramientas: perfecto
    assert (t.exacta, t.precision, t.recall) == (True, 1.0, 1.0)
    t = comparar([], ["buscar_condiciones"])  # fuera de alcance, pero buscó
    assert (t.ordenada, t.precision) == (True, 0.0)


# --- El runner ---------------------------------------------------------------------------------


def test_evaluar_caso_junta_ejecucion_veredicto_y_trayectoria(logger, fake_sleep):
    _, client = juez_client([veredicto_json([True, True])], logger, fake_sleep)
    r = evaluar.evaluar_caso(
        CASO, lambda caso: (resultado(["buscar_condiciones"]), 2.5), client, modo="grafo"
    )
    assert r["veredicto"]["correcta"] and r["trayectoria"]["ordenada"]
    assert r["categoria"] == "condiciones" and r["segundos"] == 2.5
    assert r["juez_cost_usd"] == pytest.approx(0.0001)


def test_reporte_muestra_las_fallas_con_lo_que_falta(logger, fake_sleep):
    _, client = juez_client(
        [veredicto_json([True, True]), veredicto_json([False, True], contradice=True)],
        logger,
        fake_sleep,
    )
    bien = evaluar.evaluar_caso(
        CASO, lambda c: (resultado(["buscar_condiciones"]), 2.0), client, modo="grafo"
    )
    mal = evaluar.evaluar_caso(
        {**CASO, "id": "s99"}, lambda c: (resultado([], "Sí, cubierto."), 4.0), client, modo="react"
    )
    texto = evaluar.reporte([bien, mal])
    assert "| Métrica | grafo | react |" in texto
    assert "| Exactitud (juez) | 1/1 = 1.00 | 0/1 = 0.00 |" in texto
    assert "s99 [react#1] CONTRADICE · TRAYECTORIA" in texto
    assert "falta: El robo del estéreo no está cubierto" in texto
    assert "s12" not in texto.split("Fallas")[1]


def test_desde_regenera_la_tabla_sin_llamar_al_modelo(logger, fake_sleep, tmp_path, capsys):
    _, client = juez_client([veredicto_json([True, False])], logger, fake_sleep)
    r = evaluar.evaluar_caso(
        CASO, lambda c: (resultado(["buscar_condiciones"]), 3.0), client, modo="grafo"
    )
    salida = tmp_path / "agente.jsonl"
    salida.write_text(json.dumps(r, ensure_ascii=False) + "\n", encoding="utf-8")

    assert evaluar.main(["--desde", str(salida)]) == 0
    texto = capsys.readouterr().out
    assert "| Exactitud (juez) | 0/1 = 0.00 |" in texto
    assert "falta: Los equipos de sonido están excluidos" in texto
