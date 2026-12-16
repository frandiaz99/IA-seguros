"""Pólizas y siniestros simulados (SQLite) y el filtro de cláusulas por plan."""

from polizas.datos import CLIENTES, PLANES, POLIZAS, SINIESTROS
from polizas.db import (
    DB_PATH,
    consultar_poliza,
    crear_db,
    filtro_clausulas,
    polizas_de,
    siniestros_de,
)

__all__ = [
    "CLIENTES",
    "DB_PATH",
    "PLANES",
    "POLIZAS",
    "SINIESTROS",
    "consultar_poliza",
    "crear_db",
    "filtro_clausulas",
    "polizas_de",
    "siniestros_de",
]
