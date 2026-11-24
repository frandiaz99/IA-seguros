"""Planes, pólizas y siniestros simulados.

Los datos son ficticios y los usa el golden (`data/golden/golden_v1.jsonl`). La base SQLite
se genera con `uv run scripts/simular_polizas.py`.

Un plan es un conjunto de cláusulas de las condiciones uniformes de la SSN, expresado como
familias completas (por ejemplo `CG-RH`, todo robo o hurto) más códigos sueltos. Las
cláusulas adicionales (`CA-…`) van por póliza.
"""

from __future__ import annotations

# Cláusulas comunes de emisión obligatoria: van en todos los planes.
COMUNES = ("CG-CO",)

PLANES: dict[str, dict] = {
    "RC": {
        "nombre": "Responsabilidad civil",
        "familias": ("SO-RC", "CG-RC", *COMUNES),
        "codigos": (),
    },
    "TC": {
        "nombre": "Terceros completo",
        "familias": ("SO-RC", "CG-RC", "CG-IN", "CG-RH", *COMUNES),
        # Daños: solo el riesgo cubierto, las exclusiones y el daño total (no el parcial).
        "codigos": ("CG-DA 1.1", "CG-DA 2.1", "CG-DA 4.2"),
    },
    "TR": {
        "nombre": "Todo riesgo con franquicia",
        "familias": ("SO-RC", "CG-RC", "CG-IN", "CG-RH", "CG-DA", *COMUNES),
        "codigos": (),
    },
}

# fecha_hasta en formato ISO. Hoy, para los datos del golden: 2026-11-24.
POLIZAS: list[dict] = [
    {
        "numero": "1001",
        "plan": "RC",
        "adicionales": [],
        "vigente_desde": "2026-03-01",
        "vigente_hasta": "2027-02-28",
        "vehiculo": "Auto particular",
        "uso": "particular",
        "franquicia": None,
        "version_condiciones": "2025",
    },
    {
        "numero": "1002",
        "plan": "TC",
        "adicionales": [],
        "vigente_desde": "2026-01-15",
        "vigente_hasta": "2027-01-14",
        "vehiculo": "Auto particular",
        "uso": "particular",
        "franquicia": None,
        "version_condiciones": "2025",
    },
    {
        "numero": "1003",
        "plan": "TC",
        "adicionales": ["CA-DA 1.1", "CA-DI 7.1"],
        "vigente_desde": "2026-06-01",
        "vigente_hasta": "2027-05-31",
        "vehiculo": "Auto particular",
        "uso": "particular",
        "franquicia": None,
        "version_condiciones": "2025",
    },
    {
        "numero": "1004",
        "plan": "TR",
        "adicionales": ["CA-DI 1.1"],
        "vigente_desde": "2026-09-01",
        "vigente_hasta": "2027-08-31",
        "vehiculo": "Auto particular",
        "uso": "particular",
        "franquicia": 500_000,
        "version_condiciones": "2025",
    },
    {
        "numero": "1005",
        "plan": "TC",
        "adicionales": ["CA-CC 18.1"],
        "vigente_desde": "2026-04-10",
        "vigente_hasta": "2027-04-09",
        "vehiculo": "Auto particular",
        "uso": "plataforma",
        "franquicia": None,
        "version_condiciones": "2025",
    },
    {
        "numero": "1006",
        "plan": "TC",
        "adicionales": [],
        "vigente_desde": "2025-11-01",
        "vigente_hasta": "2026-10-31",
        "vehiculo": "Auto particular",
        "uso": "particular",
        "franquicia": None,
        "version_condiciones": "2025",
    },
]

SINIESTROS: list[dict] = [
    {
        "numero": "S-2001",
        "poliza": "1003",
        "fecha": "2026-11-10",
        "tipo": "granizo",
        "estado": "en verificación",
        "pendiente": "presupuesto de reparación",
    },
    {
        "numero": "S-2002",
        "poliza": "1004",
        "fecha": "2026-11-24",
        "tipo": "choque",
        "estado": "denuncia registrada",
        "pendiente": None,
    },
]
