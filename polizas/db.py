"""Base SQLite de pólizas y siniestros simulados, y el filtro de cláusulas por póliza.

crear_db(path)                 → crea (o recrea) la base con `polizas.datos`
consultar_poliza(numero, path) → la póliza con su plan, o None
polizas_de(cliente, path)      → las pólizas de un cliente (una por auto), para la API web
filtro_clausulas(poliza)       → filtro `where` para el retrieval (Chroma y BM25)
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from polizas.datos import PLANES, POLIZAS, SINIESTROS

DB_PATH = Path(__file__).resolve().parents[1] / "var" / "polizas.db"

_ESQUEMA = """
CREATE TABLE polizas (
    numero TEXT PRIMARY KEY,
    cliente TEXT,                       -- dueño (CLIENTES); NULL: sin usuario en la web
    modelo TEXT NOT NULL,
    patente TEXT NOT NULL,
    plan TEXT NOT NULL,
    adicionales TEXT NOT NULL,          -- lista JSON de códigos CA-…
    vigente_desde TEXT NOT NULL,
    vigente_hasta TEXT NOT NULL,
    vehiculo TEXT NOT NULL,
    uso TEXT NOT NULL,
    franquicia INTEGER,
    version_condiciones TEXT NOT NULL
);
CREATE TABLE siniestros (
    numero TEXT PRIMARY KEY,
    poliza TEXT NOT NULL REFERENCES polizas(numero),
    fecha TEXT NOT NULL,
    tipo TEXT NOT NULL,
    estado TEXT NOT NULL,
    pendiente TEXT,
    descripcion TEXT,
    llave TEXT UNIQUE                   -- idempotencia de iniciar_denuncia_siniestro
);
"""


@contextmanager
def _conectar(path: Path) -> Iterator[sqlite3.Connection]:
    """Como `with sqlite3.connect(...)`, pero además cierra la conexión. El `with` de sqlite3
    solo hace commit (o rollback): la conexión queda abierta y, en Windows, el archivo no se
    puede borrar (la evaluación crea y borra una base por caso)."""
    con = sqlite3.connect(path)
    try:
        with con:
            yield con
    finally:
        con.close()


PRIMER_NUMERO_NUEVO = 3001  # Las denuncias que crea el agente: S-3001, S-3002, ...
ESTADO_PENDIENTE = "pendiente de aprobación"


def crear_db(path: Path = DB_PATH) -> Path:
    """Crea la base desde cero con los datos de `polizas.datos`. Es determinista."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with _conectar(path) as con:
        con.executescript(_ESQUEMA)
        con.executemany(
            "INSERT INTO polizas VALUES (:numero, :cliente, :modelo, :patente, :plan,"
            " :adicionales, :vigente_desde, :vigente_hasta, :vehiculo, :uso, :franquicia,"
            " :version_condiciones)",
            [{**p, "adicionales": json.dumps(p["adicionales"])} for p in POLIZAS],
        )
        con.executemany(
            "INSERT INTO siniestros (numero, poliza, fecha, tipo, estado, pendiente)"
            " VALUES (:numero, :poliza, :fecha, :tipo, :estado, :pendiente)",
            SINIESTROS,
        )
    return path


def consultar_poliza(numero: str, path: Path = DB_PATH, hoy: date | None = None) -> dict | None:
    """La póliza con su plan y si está vigente `hoy`, o None si no existe."""
    with _conectar(path) as con:
        con.row_factory = sqlite3.Row
        fila = con.execute("SELECT * FROM polizas WHERE numero = ?", (numero,)).fetchone()
    if fila is None:
        return None
    poliza = dict(fila)
    poliza["adicionales"] = json.loads(poliza["adicionales"])
    poliza["plan_nombre"] = PLANES[poliza["plan"]]["nombre"]
    hoy = hoy or date.today()
    poliza["vigente"] = poliza["vigente_desde"] <= hoy.isoformat() <= poliza["vigente_hasta"]
    return poliza


def polizas_de(cliente: str, path: Path = DB_PATH, hoy: date | None = None) -> list[dict]:
    """Las pólizas de `cliente`, ordenadas por número, con el mismo formato que
    `consultar_poliza`. Lista vacía si el cliente no tiene ninguna."""
    with _conectar(path) as con:
        numeros = [
            fila[0]
            for fila in con.execute(
                "SELECT numero FROM polizas WHERE cliente = ? ORDER BY numero", (cliente,)
            )
        ]
    return [consultar_poliza(n, path, hoy) for n in numeros]


def siniestros_de(numero_poliza: str, path: Path = DB_PATH) -> list[dict]:
    with _conectar(path) as con:
        con.row_factory = sqlite3.Row
        filas = con.execute(
            "SELECT * FROM siniestros WHERE poliza = ? ORDER BY fecha", (numero_poliza,)
        ).fetchall()
    return [dict(f) for f in filas]


def registrar_denuncia(
    numero_poliza: str,
    fecha: str,
    tipo: str,
    descripcion: str,
    llave: str,
    path: Path = DB_PATH,
) -> tuple[dict, bool]:
    """Registra una denuncia `pendiente de aprobación` y regresa `(siniestro, duplicado)`.

    Idempotente de dos formas:
    - con la misma `llave` (el mismo pedido reintentado) regresa la denuncia que ya existe;
    - si la póliza ya tiene un siniestro del mismo tipo y la misma fecha (por ejemplo, el
      cliente la hizo antes por otro canal), regresa ese y no crea otro.
    """
    with _conectar(path) as con:
        con.row_factory = sqlite3.Row
        previo = con.execute(
            "SELECT * FROM siniestros WHERE llave = ? OR (poliza = ? AND fecha = ? AND tipo = ?)",
            (llave, numero_poliza, fecha, tipo),
        ).fetchone()
        if previo is not None:
            return dict(previo), True
        nuevos = con.execute("SELECT COUNT(*) FROM siniestros WHERE llave IS NOT NULL").fetchone()[
            0
        ]
        siniestro = {
            "numero": f"S-{PRIMER_NUMERO_NUEVO + nuevos}",
            "poliza": numero_poliza,
            "fecha": fecha,
            "tipo": tipo,
            "estado": ESTADO_PENDIENTE,
            "pendiente": "aprobación de un operador",
            "descripcion": descripcion,
            "llave": llave,
        }
        con.execute(
            "INSERT INTO siniestros VALUES (:numero, :poliza, :fecha, :tipo, :estado,"
            " :pendiente, :descripcion, :llave)",
            siniestro,
        )
    return siniestro, False


def filtro_clausulas(poliza: dict) -> dict:
    """`where` que deja solo las cláusulas que aplican a la póliza: las familias y códigos
    de su plan más sus cláusulas adicionales."""
    plan = PLANES[poliza["plan"]]
    codigos = [*plan["codigos"], *poliza["adicionales"]]
    condiciones: list[dict] = [{"familia": {"$in": list(plan["familias"])}}]
    if codigos:
        condiciones.append({"codigo": {"$in": codigos}})
    return condiciones[0] if len(condiciones) == 1 else {"$or": condiciones}
