"""Crea en Supabase Auth un usuario de prueba por cliente de `polizas.datos.CLIENTES`.

    uv run scripts/crear_usuarios_demo.py
    uv run scripts/crear_usuarios_demo.py --resetear   # contraseñas nuevas

Usa la API de administración de Supabase con SUPABASE_SERVICE_ROLE_KEY (del `.env`, nunca
del repo). Cada usuario lleva `cliente_id` en `app_metadata`: ese campo solo lo escribe la
compañía (esta llave), el usuario no puede cambiarlo, y viaja firmado dentro de su JWT. Así
la API sabe de quién son las pólizas sin preguntárselo al usuario ni al LLM.

Es idempotente: si el usuario ya existe, solo le asegura el `cliente_id`. Las contraseñas se
generan al azar y quedan en `var/usuarios_demo.txt` (fuera del repo); no se imprimen.
"""

from __future__ import annotations

import argparse
import secrets
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from core.config import get_settings  # noqa: E402
from polizas import CLIENTES  # noqa: E402

SALIDA = ROOT / "var" / "usuarios_demo.txt"
DOMINIO = "example.com"  # Reservado para ejemplos: nunca es una casilla real.


def email_de(cliente_id: str) -> str:
    return f"demo-{cliente_id}@{DOMINIO}"


def _leer_guardadas(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    pares = (linea.split(" ", 1) for linea in path.read_text(encoding="utf-8").splitlines())
    return {email: clave for email, clave in pares}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Crea los usuarios de prueba en Supabase.")
    parser.add_argument("--resetear", action="store_true", help="Genera contraseñas nuevas.")
    args = parser.parse_args(argv)

    settings = get_settings()
    if not settings.supabase_url or settings.supabase_service_role_key is None:
        print("Faltan SUPABASE_URL o SUPABASE_SERVICE_ROLE_KEY en el .env.", file=sys.stderr)
        return 1
    # Con las llaves nuevas (sb_secret_…) alcanza el header apikey: el gateway de Supabase
    # la cambia por un JWT de service_role. Con la llave legacy (un JWT) también funciona.
    llave = settings.supabase_service_role_key.get_secret_value()
    admin = httpx.Client(
        base_url=f"{settings.supabase_url}/auth/v1/admin",
        headers={"apikey": llave},
        timeout=15,
    )

    existentes = {
        u["email"]: u for u in admin.get("/users", params={"per_page": 1000}).json()["users"]
    }
    guardadas = _leer_guardadas(SALIDA)
    for cliente_id in CLIENTES:
        email = email_de(cliente_id)
        metadata = {"cliente_id": cliente_id}
        usuario = existentes.get(email)
        cuerpo: dict = {"app_metadata": metadata}
        if usuario is None or args.resetear or email not in guardadas:
            guardadas[email] = secrets.token_urlsafe(12)
            cuerpo["password"] = guardadas[email]
        if usuario is None:
            r = admin.post("/users", json={"email": email, "email_confirm": True, **cuerpo})
            accion = "creado"
        else:
            r = admin.put(f"/users/{usuario['id']}", json=cuerpo)
            accion = "actualizado"
        r.raise_for_status()
        print(f"{email}: {accion} (cliente {cliente_id})")

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(
        "".join(f"{email} {clave}\n" for email, clave in sorted(guardadas.items())),
        encoding="utf-8",
    )
    print(f"Contraseñas en {SALIDA.relative_to(ROOT)} (fuera del repo).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
