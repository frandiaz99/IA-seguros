"""Quién pregunta: la sesión que la API web saca del token verificado de Supabase.

La identidad la pone el código, nunca el LLM ni lo que escriba el usuario ("soy el dueño
de la 1005" no cambia nada). De la sesión salen tres cosas:

- `rol` para el `ToolRunner`: "anonimo" (solo condiciones generales) o "asegurado".
- `polizas`: las únicas que pueden tocar las herramientas (`polizas_permitidas`).
- `contexto()`: el texto que el prompt v4 recibe como `sesion`.

La CLI y las evaluaciones no usan sesión (`None`): ven todas las pólizas, como antes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from polizas.db import DB_PATH, polizas_de

if TYPE_CHECKING:
    from agents.tools import ToolRunner
    from contracts.tool_schemas import ToolSpec


@dataclass(frozen=True)
class Sesion:
    cliente_id: str | None = None  # None: no inició sesión
    polizas: tuple[str, ...] = ()

    @classmethod
    def anonima(cls) -> Sesion:
        return cls()

    @classmethod
    def de_cliente(cls, cliente_id: str, db: Path = DB_PATH) -> Sesion:
        return cls(cliente_id, tuple(p["numero"] for p in polizas_de(cliente_id, db)))

    @property
    def rol(self) -> str:
        return "asegurado" if self.cliente_id else "anonimo"

    @property
    def permitidas(self) -> frozenset[str]:
        return frozenset(self.polizas)

    def contexto(self) -> str:
        if not self.cliente_id:
            return (
                "El cliente NO inició sesión. Solo podés buscar en las condiciones generales "
                "(buscar_condiciones sin numero_poliza). No podés consultar pólizas, siniestros "
                "ni iniciar denuncias."
            )
        n = len(self.polizas)
        return (
            f"El cliente inició sesión y tiene {n} póliza{'s' if n != 1 else ''} de auto. "
            "Solo podés usar esas: para saber cuáles son, usá listar_mis_polizas."
        )


def herramientas_de(
    sesion: Sesion | None, retriever: Any, db: Path = DB_PATH, **runner_kwargs: Any
) -> tuple[list[ToolSpec], ToolRunner]:
    """Las herramientas que ve el modelo y el `ToolRunner` que las controla, según la sesión.

    Sin sesión (CLI, evaluaciones): todas, rol "asegurado", sin filtro de pólizas. Con sesión:
    las herramientas quedan ligadas a sus pólizas y el modelo solo ve las que su rol permite.
    El runner igual revisa el permiso en cada llamada: son dos capas, no una.
    """
    import tools.seguros as seguros
    from agents.tools import ToolRunner

    if sesion is None:
        tools = seguros.herramientas(retriever, db)
        return tools, ToolRunner(tools, rol="asegurado", **runner_kwargs)
    tools = seguros.herramientas(retriever, db, polizas_permitidas=sesion.permitidas)
    runner = ToolRunner(tools, rol=sesion.rol, **runner_kwargs)
    return [t for t in tools if runner.permitida(t.name)], runner
