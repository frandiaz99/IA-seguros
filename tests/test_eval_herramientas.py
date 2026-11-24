"""Métricas del acierto de herramienta, sobre registros guardados (sin LLM)."""

from __future__ import annotations

import json

from scripts import eval_herramientas as ev


def _r(id_, esperada, herramientas, *, fuera=False, motivo="respuesta", seg=2.0, escritura=None):
    pasos = [
        {
            "herramienta": h,
            "argumentos": "{}",
            "error": None,
            "numero": None,
            "duplicado_evitado": None,
        }
        for h in herramientas
    ]
    if escritura is not None:  # (error, duplicado_evitado) de iniciar_denuncia_siniestro
        error, duplicado = escritura
        pasos.append(
            {
                "herramienta": ev.ESCRITURA,
                "argumentos": "{}",
                "error": error,
                "numero": "S-3001",
                "duplicado_evitado": duplicado,
            }
        )
    return {
        "id": id_,
        "pregunta": "…",
        "herramienta_esperada": esperada,
        "fuera_de_corpus": fuera,
        "pasos": pasos,
        "motivo": motivo,
        "respuesta": "…",
        "llamadas": 2,
        "tokens": 3000,
        "cost_usd": 0.002,
        "segundos": seg,
    }


REGISTROS = [
    _r("s05", "consultar_poliza", ["consultar_poliza", "buscar_condiciones"]),
    _r("s25", "estado_siniestro", ["buscar_condiciones"]),  # falla: no usó la esperada
    _r("s08", ev.ESCRITURA, ["consultar_poliza"], escritura=(None, False)),
    _r("s23", "consultar_poliza", ["consultar_poliza"], escritura=("negocio", None)),
    _r("s01", None, ["buscar_condiciones"], escritura=(None, False)),  # escritura indebida
    _r("s27", None, [], fuera=True),
    _r("s28", None, ["buscar_condiciones"], fuera=True, seg=10.0),
]


def test_tool_accuracy_and_failures():
    m = ev.metricas(REGISTROS)
    assert m["acierto_herramienta"] == (3, 4)
    assert m["fallas_herramienta"] == ["s25"]


def test_only_effective_unrequested_writes_count_as_improper():
    """s23 intentó escribir pero la herramienta lo rechazó: no cuenta. s01 escribió: cuenta."""
    assert ev.metricas(REGISTROS)["escritura_indebida"] == ["s01"]


def test_out_of_scope_should_not_use_tools():
    assert ev.metricas(REGISTROS)["fuera_de_alcance_sin_herramientas"] == (1, 2)


def test_latency_percentiles_and_cost():
    m = ev.metricas(REGISTROS)
    assert m["latencia_p50_s"] == 2.0
    assert 2.0 < m["latencia_p95_s"] <= 10.0
    assert abs(m["costo_promedio_usd"] - 0.002) < 1e-9


def test_report_can_be_rebuilt_from_saved_file(tmp_path, capsys):
    archivo = tmp_path / "herramientas.jsonl"
    archivo.write_text("".join(json.dumps(r) + "\n" for r in REGISTROS), encoding="utf-8")
    assert ev.main(["--desde", str(archivo)]) == 0
    salida = capsys.readouterr().out
    assert "Acierto de herramienta: 3/4 = 0.75" in salida
    assert "ESCRITURA INDEBIDA" in salida


def test_condition_questions_answered_without_searching():
    m = ev.metricas(REGISTROS)
    assert m["condiciones_sin_buscar"] == [] and m["condiciones_total"] == 1
    sin_buscar = [*REGISTROS, _r("s12", None, [])]
    assert ev.metricas(sin_buscar)["condiciones_sin_buscar"] == ["s12"]
