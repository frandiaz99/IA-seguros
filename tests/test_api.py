"""La API web con LLM y retriever falsos, y tokens firmados con una clave local. Sin red."""

from __future__ import annotations

import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

import tools.seguros as seguros
from api.app import crear_app
from api.auth import VerificadorSupabase
from api.limites import LimiteDeUso
from core.llm_client import LLMClient
from tests.conftest import FakeProvider, make_response
from tests.test_herramientas import HOY, RetrieverFalso, _paso

URL = "https://proyecto.supabase.co"
CLAVE = ec.generate_private_key(ec.SECP256R1())


def token(cliente_id: str | None = "c1", *, clave=CLAVE, vence_en: int = 3600, sub="u1") -> str:
    claims = {
        "sub": sub,
        "aud": "authenticated",
        "iss": f"{URL}/auth/v1",
        "exp": int(time.time()) + vence_en,
        "app_metadata": {"cliente_id": cliente_id} if cliente_id else {},
    }
    return jwt.encode(claims, clave, algorithm="ES256")


def auth(t: str) -> dict:
    return {"Authorization": f"Bearer {t}"}


@pytest.fixture(autouse=True)
def _hoy_fijo(monkeypatch):
    monkeypatch.setattr(seguros, "hoy", lambda: HOY)


@pytest.fixture
def crear(polizas_db, tmp_path, logger, fake_sleep):
    """`crear(guion, **kwargs)`: la app con un LLM que responde los pasos del guion."""

    def _crear(guion: list[str], **kwargs) -> TestClient:
        provider = FakeProvider("fake", [make_response(text=t) for t in guion])
        app = crear_app(
            settings=SimpleNamespace(supabase_url=URL, supabase_publishable_key="sb_publishable_x"),
            cliente_llm=LLMClient([provider], logger=logger, sleep=fake_sleep),
            retriever=RetrieverFalso(),
            verificador=VerificadorSupabase(URL, obtener_clave=lambda t: CLAVE.public_key()),
            db=polizas_db,
            checkpoints=tmp_path / "checkpoints.db",
            tool_log_path=None,
            **kwargs,
        )
        return TestClient(app)

    return _crear


RESPONDE = _paso(accion="responder", respuesta="Según las condiciones [CG-DA 4.2]…")


def test_health_y_config_sin_sesion(crear):
    with crear([]) as api:
        assert api.get("/health").json() == {"status": "ok"}
        assert api.get("/config").json()["supabase_url"] == URL
        assert "Asistente de seguro automotor" in api.get("/").text


def test_mis_polizas_pide_sesion_y_valida_el_token(crear):
    with crear([]) as api:
        assert api.get("/mis-polizas").status_code == 401
        polizas = api.get("/mis-polizas", headers=auth(token("c1"))).json()["polizas"]
        assert [p["numero"] for p in polizas] == ["1002", "1004"]
        otra_clave = ec.generate_private_key(ec.SECP256R1())
        assert api.get("/mis-polizas", headers=auth(token(clave=otra_clave))).status_code == 401
        assert api.get("/mis-polizas", headers=auth(token(vence_en=-10))).status_code == 401
        assert api.get("/mis-polizas", headers={"Authorization": "Basic x"}).status_code == 401


def test_chat_anonimo_responde_y_tiene_limite(crear):
    with crear([RESPONDE], limite_anonimo=LimiteDeUso(1)) as api:
        r = api.post("/chat", json={"pregunta": "¿Cuándo hay destrucción total?"})
        assert r.status_code == 200 and r.json()["estado"] == "respondida"
        segunda = api.post("/chat", json={"pregunta": "¿Y el granizo?"})
        assert segunda.status_code == 429 and "Iniciá sesión" in segunda.json()["detail"]


def test_denuncia_queda_pendiente_y_solo_la_ve_su_dueno(crear):
    denuncia = _paso(
        accion="usar_herramienta",
        herramienta="iniciar_denuncia_siniestro",
        argumentos_json='{"numero_poliza": "1004", "fecha": "2026-11-20", "tipo": "robo",'
        ' "descripcion": "Me robaron el auto anoche."}',
    )
    with crear([denuncia]) as api:
        r = api.post("/chat", json={"pregunta": "Me robaron la Hilux"}, headers=auth(token()))
        datos = r.json()
        assert datos["estado"] == "esperando_aprobacion" and "pendiente" in datos["respuesta"]
        ruta = f"/ejecuciones/{datos['ejecucion']}"
        assert api.get(ruta, headers=auth(token("c1"))).json()["estado"] == "esperando_aprobacion"
        assert api.get(ruta, headers=auth(token("c2", sub="u2"))).status_code == 404
        sin_cliente = api.get(ruta, headers=auth(token(None, sub="u3")))
        assert sin_cliente.status_code == 404


def test_historial_llega_al_prompt(crear):
    with crear([RESPONDE]) as api:
        historial = [{"pregunta": "¿Mi póliza cubre granizo?", "respuesta": "¿La del Gol?"}]
        r = api.post(
            "/chat",
            json={"pregunta": "La del Gol", "historial": historial},
            headers=auth(token()),
        )
        assert r.json()["estado"] == "respondida"
