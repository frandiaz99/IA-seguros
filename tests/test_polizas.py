from __future__ import annotations

from datetime import date

from knowledge.lexical import matches
from polizas import PLANES, consultar_poliza, filtro_clausulas, siniestros_de

HOY = date(2026, 11, 24)


def test_consultar_poliza_returns_plan_and_vigencia(polizas_db):
    p = consultar_poliza("1003", polizas_db, hoy=HOY)
    assert p["plan"] == "TC" and p["plan_nombre"] == "Terceros completo"
    assert p["adicionales"] == ["CA-DA 1.1", "CA-DI 7.1"]
    assert p["vigente"] is True


def test_expired_and_unknown_policies(polizas_db):
    assert consultar_poliza("1006", polizas_db, hoy=HOY)["vigente"] is False
    assert consultar_poliza("9999", polizas_db, hoy=HOY) is None


def test_siniestros_de(polizas_db):
    assert [s["numero"] for s in siniestros_de("1004", polizas_db)] == ["S-2002"]
    assert siniestros_de("1001", polizas_db) == []


def test_filtro_rc_only_allows_rc_and_common_clauses(polizas_db):
    w = filtro_clausulas(consultar_poliza("1001", polizas_db, hoy=HOY))
    assert matches({"familia": "CG-RC", "codigo": "CG-RC 1.1"}, w)
    assert matches({"familia": "CG-CO", "codigo": "CG-CO 16.1"}, w)
    assert not matches({"familia": "CG-RH", "codigo": "CG-RH 1.1"}, w)


def test_filtro_tc_excludes_partial_damage_unless_additional(polizas_db):
    sin_granizo = filtro_clausulas(consultar_poliza("1002", polizas_db, hoy=HOY))
    con_granizo = filtro_clausulas(consultar_poliza("1003", polizas_db, hoy=HOY))
    assert matches({"familia": "CG-DA", "codigo": "CG-DA 4.2"}, sin_granizo)
    assert not matches({"familia": "CG-DA", "codigo": "CG-DA 3.2"}, sin_granizo)
    assert not matches({"familia": "CA-DA", "codigo": "CA-DA 1.1"}, sin_granizo)
    assert matches({"familia": "CA-DA", "codigo": "CA-DA 1.1"}, con_granizo)


def test_every_plan_includes_common_clauses():
    assert all("CG-CO" in plan["familias"] for plan in PLANES.values())


class _RetrieverFalso:
    """Devuelve chunks fijos y respeta `where` con el mismo `matches` que BM25."""

    def __init__(self, metadatos: list[dict]) -> None:
        from knowledge.store import Hit

        self.hits = [Hit(f"c{i}", f"texto {i}", m, 0.1 * i) for i, m in enumerate(metadatos)]

    def search(self, pregunta, k=5, where=None):
        return [h for h in self.hits if matches(h.metadatos, where)][:k]


def test_busqueda_doble_marks_what_the_plan_does_not_include(polizas_db):
    from polizas.busqueda import buscar_en_poliza

    retriever = _RetrieverFalso(
        [
            {"familia": "CA-DA", "codigo": "CA-DA 1.1"},  # granizo: no está en la 1002
            {"familia": "CG-DA", "codigo": "CG-DA 4.2"},  # daño total: sí está
            {"familia": "CG-DA", "codigo": "CG-DA 3.2"},  # daño parcial: no está
            {"familia": "CG-CO", "codigo": "CG-CO 16.1"},  # comunes: sí está
        ]
    )
    poliza = consultar_poliza("1002", polizas_db, hoy=HOY)
    hits = buscar_en_poliza(retriever, "granizo", poliza, k=5, extra=2)
    marcas = [(h.metadatos["codigo"], h.metadatos["en_plan"]) for h in hits]
    assert marcas == [
        ("CG-DA 4.2", True),
        ("CG-CO 16.1", True),
        ("CA-DA 1.1", False),
        ("CG-DA 3.2", False),
    ]
    sin_extra = buscar_en_poliza(retriever, "granizo", poliza, k=5, extra=0)
    assert all(h.metadatos["en_plan"] for h in sin_extra)


def test_etiqueta_shows_the_out_of_plan_mark():
    from knowledge.rag import FUERA_DEL_PLAN, etiqueta

    base = {"codigo": "CA-DA 1.1", "seccion": "GRANIZO", "pagina": 29}
    assert FUERA_DEL_PLAN in etiqueta({**base, "en_plan": False})
    assert FUERA_DEL_PLAN not in etiqueta({**base, "en_plan": True})
    assert FUERA_DEL_PLAN not in etiqueta(base)
