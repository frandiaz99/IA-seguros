"""Verifica el token de Supabase y arma la `Sesion`.

El navegador inicia sesión contra Supabase (supabase-js) y manda el access token en
`Authorization: Bearer …`. Acá se verifica la firma con la clave pública del proyecto
(JWKS, ES256): no hace falta ningún secreto en la API, y un token falsificado o vencido no
pasa. Del token sale `app_metadata.cliente_id`, que solo puede escribir la compañía.

- Sin header: sesión anónima (solo condiciones generales).
- Header inválido: 401. No se degrada en silencio a anónimo: así un error de la página se ve.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jwt

from agents.sesion import Sesion
from polizas.db import DB_PATH

ALGORITMOS = ["ES256", "RS256"]  # claves asimétricas de Supabase; nunca HS256 (secreto)
AUDIENCIA = "authenticated"


class TokenInvalido(Exception):
    """El token no se pudo verificar: firma, vencimiento, emisor o audiencia."""


@dataclass(frozen=True)
class Usuario:
    id: str  # el `sub` del token: el id del usuario en Supabase Auth
    sesion: Sesion


class VerificadorSupabase:
    def __init__(
        self, supabase_url: str, *, obtener_clave: Callable[[str], Any] | None = None
    ) -> None:
        self.emisor = f"{supabase_url.rstrip('/')}/auth/v1"
        if obtener_clave is None:
            # Descarga las claves públicas la primera vez y las guarda una hora.
            jwks = jwt.PyJWKClient(f"{self.emisor}/.well-known/jwks.json", lifespan=3600)

            def obtener_clave(token: str) -> Any:
                return jwks.get_signing_key_from_jwt(token).key

        self._obtener_clave = obtener_clave

    def verificar(self, token: str) -> dict:
        try:
            return jwt.decode(
                token,
                self._obtener_clave(token),
                algorithms=ALGORITMOS,
                audience=AUDIENCIA,
                issuer=self.emisor,
                options={"require": ["exp", "sub"]},
            )
        except jwt.PyJWTError as e:
            raise TokenInvalido(str(e)) from e


def usuario_desde_header(
    authorization: str | None, verificador: VerificadorSupabase | None, db: Path = DB_PATH
) -> Usuario | None:
    """El usuario del header `Authorization`, o None si no vino (anónimo)."""
    if not authorization:
        return None
    tipo, _, token = authorization.partition(" ")
    if tipo.lower() != "bearer" or not token:
        raise TokenInvalido("se esperaba 'Authorization: Bearer <token>'")
    if verificador is None:
        raise TokenInvalido("la API no tiene configurado el login (SUPABASE_URL)")
    claims = verificador.verificar(token)
    cliente_id = (claims.get("app_metadata") or {}).get("cliente_id")
    # Un usuario sin cliente asociado no ve pólizas: es como anónimo, pero con su cuota.
    sesion = Sesion.de_cliente(cliente_id, db) if cliente_id else Sesion.anonima()
    return Usuario(claims["sub"], sesion)
