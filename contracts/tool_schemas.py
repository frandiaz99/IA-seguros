"""Contratos de las herramientas: qué recibe cada una y cómo se le describe al modelo.

`ToolSpec` y `tool_error` vienen del repo del curso (Clases 3 y 5). Los modelos de
argumentos son los del agente de seguros. Las herramientas listas para usar se arman en
`tools/seguros.py`, porque necesitan la base de pólizas y el retriever.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from contracts.structured_output import sanitize_schema

ErrorTipo = Literal["validacion", "negocio", "transitorio", "permanente", "permiso", "limite"]
TipoSiniestro = Literal["choque", "robo", "granizo", "incendio", "cristales", "otro"]
NumeroPoliza = Field(pattern=r"^\d{4}$", description="Número de póliza de 4 dígitos, ej. 1002")


def tool_error(
    tipo: ErrorTipo, mensaje: str, *, reintentable: bool = False, sugerencia: str | None = None
) -> dict:
    """Error de herramienta con forma fija, para que el modelo sepa qué hacer después.

    `reintentable` dice si repetir la misma llamada podría funcionar; `sugerencia`, qué
    probar en su lugar.
    """
    return {
        "error": {
            "tipo": tipo,
            "mensaje": mensaje,
            "reintentable": reintentable,
            "sugerencia": sugerencia,
        }
    }


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[..., dict]
    # El handler recibe además el `request_id` de quien llama (para la idempotencia). Lo
    # pasa el ToolRunner; nunca sale de los argumentos del modelo.
    needs_request_id: bool = False

    def to_openai(self) -> dict:
        """Definición en el formato `tools` de la API compatible con OpenAI."""
        parameters = sanitize_schema(self.args_model.model_json_schema(), strict=False)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


class ConsultarPolizaArgs(BaseModel):
    numero_poliza: str = NumeroPoliza


class EstadoSiniestroArgs(BaseModel):
    numero_poliza: str = NumeroPoliza


class ListarMisPolizasArgs(BaseModel):
    """Sin argumentos: el cliente sale de la sesión (lo pone el código), nunca del modelo."""


class BuscarCondicionesArgs(BaseModel):
    consulta: str = Field(
        min_length=3,
        description=(
            "Qué buscar en las condiciones, con palabras de la póliza: 'granizo daño "
            "parcial', 'plazo denuncia del siniestro', 'exclusiones robo'"
        ),
    )
    numero_poliza: str | None = Field(
        default=None,
        pattern=r"^\d{4}$",
        description=(
            "La póliza del cliente, si la dio. Con ella se busca en las cláusulas de su plan "
            "y se marcan las que su plan no incluye."
        ),
    )


class IniciarDenunciaArgs(BaseModel):
    numero_poliza: str = NumeroPoliza
    fecha: date = Field(description="Fecha del siniestro (AAAA-MM-DD), dicha por el cliente")
    tipo: TipoSiniestro
    descripcion: str = Field(
        min_length=10,
        max_length=500,
        description="Qué pasó, dónde y si hubo terceros, con las palabras del cliente",
    )
