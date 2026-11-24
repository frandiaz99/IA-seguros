"""Genera la base SQLite de pólizas y siniestros simulados (datos ficticios).

uv run scripts/simular_polizas.py
uv run scripts/simular_polizas.py --db var/polizas.db
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from polizas import DB_PATH, POLIZAS, SINIESTROS, crear_db  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Crea la base de pólizas simuladas.")
    parser.add_argument("--db", type=Path, default=DB_PATH, help=f"Ruta de la base ({DB_PATH}).")
    args = parser.parse_args(argv)
    path = crear_db(args.db)
    print(f"{path}: {len(POLIZAS)} pólizas · {len(SINIESTROS)} siniestros (datos ficticios)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
