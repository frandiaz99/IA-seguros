"""Las herramientas del agente de seguros.

| Herramienta                  | Permiso   | Qué hace                                             |
|------------------------------|-----------|------------------------------------------------------|
| consultar_poliza             | lectura   | Plan, cláusulas adicionales, vigencia y franquicia   |
| buscar_condiciones           | publica   | RAG con búsqueda doble (lo del plan + lo que falta)  |
| estado_siniestro             | lectura   | Siniestros de una póliza y su estado                 |
| iniciar_denuncia_siniestro   | escritura | Denuncia pendiente de aprobación; idempotente        |
| listar_mis_polizas           | lectura   | Solo con sesión (API web): las pólizas del cliente   |

`herramientas(retriever, db)` las devuelve listas para el agente. Con
`polizas_permitidas` (la API web, a partir de la sesión verificada) cada herramienta solo
ve esas pólizas: una ajena responde igual que una inexistente, para no revelar que existe.
Sin ese argumento (CLI, evaluaciones) no hay filtro, como antes. Los handlers reciben
los argumentos ya validados con Pydantic (lo hace el `ToolRunner`) y nunca lanzan errores
de negocio: los devuelven con `tool_error`, para que el modelo los explique.
"""

from __future__ import annotations

import hashlib
from datetime import date
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from contracts.tool_schemas import (
    BuscarCondicionesArgs,
    ConsultarPolizaArgs,
    EstadoSiniestroArgs,
    IniciarDenunciaArgs,
    ListarMisPolizasArgs,
    ToolSpec,
    tool_error,
)
from knowledge.rag import etiqueta
from polizas.busqueda import buscar_en_poliza
from polizas.db import DB_PATH, consultar_poliza, registrar_denuncia, siniestros_de

if TYPE_CHECKING:
    from knowledge.retrieval import Retriever

K = 4  # Cláusulas del plan por búsqueda (más hasta 2 fuera del plan).
# Caracteres por cláusula en la observación. Igual al chunk más largo (1.599): con 900, las
# exclusiones de CG-RH 2.1 y CG-RC 2.1 (después del carácter 1.000) no llegaban al agente.
TEXTO_MAX = 1_600


def hoy() -> date:
    """Separado para poder fijar la fecha en los tests."""
    return date.today()


def _recortar(texto: str) -> str:
    texto = " ".join(texto.split())
    return texto if len(texto) <= TEXTO_MAX else texto[: TEXTO_MAX - 1] + "…"


Permitidas = frozenset[str] | None  # None: sin filtro (CLI y evaluaciones)


def _poliza_o_error(numero: str, db: Path, permitidas: Permitidas = None) -> dict:
    if permitidas is not None and numero not in permitidas:
        # El mismo mensaje exista o no: no se revela si el número es de otro cliente.
        if not permitidas:  # sin sesión (o un usuario sin pólizas): nada que listar
            return tool_error(
                "negocio",
                f"Sin una sesión con pólizas no se puede consultar la póliza {numero}",
                sugerencia=(
                    "Respondé con las condiciones generales (buscar_condiciones sin "
                    "numero_poliza) y decile que para ver su póliza tiene que iniciar sesión."
                ),
            )
        return tool_error(
            "negocio",
            f"La póliza {numero} no está entre las pólizas del cliente",
            sugerencia="Usá listar_mis_polizas para ver cuáles tiene, o pedile que confirme.",
        )
    poliza = consultar_poliza(numero, db, hoy=hoy())
    if poliza is None:
        return tool_error(
            "negocio",
            f"No existe la póliza {numero}",
            sugerencia="Pedile al cliente que confirme el número de póliza.",
        )
    return poliza


def h_consultar_poliza(
    args: ConsultarPolizaArgs, *, db: Path, permitidas: Permitidas = None
) -> dict:
    poliza = _poliza_o_error(args.numero_poliza, db, permitidas)
    if "error" in poliza:
        return poliza
    return {
        "numero": poliza["numero"],
        "plan": f"{poliza['plan']} ({poliza['plan_nombre']})",
        "clausulas_adicionales": poliza["adicionales"],
        "vigente": poliza["vigente"],
        "vigencia": f"{poliza['vigente_desde']} a {poliza['vigente_hasta']}",
        "uso": poliza["uso"],
        "franquicia": poliza["franquicia"],
    }


def h_buscar_condiciones(
    args: BuscarCondicionesArgs, *, retriever: Retriever, db: Path, permitidas: Permitidas = None
) -> dict:
    if args.numero_poliza:
        poliza = _poliza_o_error(args.numero_poliza, db, permitidas)
        if "error" in poliza:
            return poliza
        hits = buscar_en_poliza(retriever, args.consulta, poliza, k=K)
    else:
        hits = retriever.search(args.consulta, k=K)
    if not hits:
        return {"resultados": [], "nota": "Sin resultados: probá con otras palabras."}
    return {
        "resultados": [{"ref": etiqueta(h.metadatos), "texto": _recortar(h.texto)} for h in hits]
    }


def h_estado_siniestro(
    args: EstadoSiniestroArgs, *, db: Path, permitidas: Permitidas = None
) -> dict:
    poliza = _poliza_o_error(args.numero_poliza, db, permitidas)
    if "error" in poliza:
        return poliza
    siniestros = [
        {k: s[k] for k in ("numero", "fecha", "tipo", "estado", "pendiente")}
        for s in siniestros_de(args.numero_poliza, db)
    ]
    return {"poliza": args.numero_poliza, "siniestros": siniestros}


def idempotency_key(request_id: str, args: IniciarDenunciaArgs) -> str:
    """Misma petición + misma póliza, fecha y tipo → misma llave (el reintento no duplica)."""
    base = f"{request_id}|{args.numero_poliza}|{args.fecha.isoformat()}|{args.tipo}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]


def h_iniciar_denuncia(
    args: IniciarDenunciaArgs, *, db: Path, request_id: str, permitidas: Permitidas = None
) -> dict:
    poliza = _poliza_o_error(args.numero_poliza, db, permitidas)
    if "error" in poliza:
        return poliza
    if not poliza["vigente"]:
        return tool_error(
            "negocio",
            f"La póliza {args.numero_poliza} no está vigente "
            f"(vigencia {poliza['vigente_desde']} a {poliza['vigente_hasta']})",
            sugerencia="No inicies la denuncia: explicá que no hay cobertura y derivá.",
        )
    if args.fecha > hoy():
        return tool_error("validacion", "La fecha del siniestro no puede ser futura")
    siniestro, duplicado = registrar_denuncia(
        args.numero_poliza,
        args.fecha.isoformat(),
        args.tipo,
        args.descripcion,
        idempotency_key(request_id, args),
        db,
    )
    return {
        "numero": siniestro["numero"],
        "estado": siniestro["estado"],
        "duplicado_evitado": duplicado,
        "nota": (
            "Ya existía una denuncia para ese hecho: no se creó otra."
            if duplicado
            else "Queda pendiente de aprobación de un operador: todavía no está confirmada."
        ),
    }


def h_listar_mis_polizas(
    args: ListarMisPolizasArgs, *, db: Path, permitidas: frozenset[str]
) -> dict:
    polizas = [consultar_poliza(n, db, hoy=hoy()) for n in sorted(permitidas)]
    return {
        "polizas": [
            {
                "numero": p["numero"],
                "vehiculo": f"{p['modelo']} ({p['patente']})",
                "plan": f"{p['plan']} ({p['plan_nombre']})",
                "vigente": p["vigente"],
            }
            for p in polizas
            if p is not None
        ]
    }


def herramientas(
    retriever: Retriever, db: Path = DB_PATH, *, polizas_permitidas: Permitidas = None
) -> list[ToolSpec]:
    """Las herramientas, ligadas al retriever, a la base y, si hay sesión, a sus pólizas."""
    permitidas = polizas_permitidas
    specs = [
        ToolSpec(
            name="consultar_poliza",
            description=(
                "Datos de una póliza por su número: plan, cláusulas adicionales, si está "
                "vigente, uso del vehículo y franquicia. Úsala primero cuando el cliente da "
                "un número de póliza. No adivines números."
            ),
            args_model=ConsultarPolizaArgs,
            handler=partial(h_consultar_poliza, db=db, permitidas=permitidas),
        ),
        ToolSpec(
            name="buscar_condiciones",
            description=(
                "Busca en las condiciones del seguro automotor y devuelve cláusulas con su ref "
                "(código, título y página). Si pasás numero_poliza, busca en las cláusulas de "
                "su plan y agrega al final las relevantes que el plan NO incluye, marcadas "
                "'NO INCLUIDA EN EL PLAN DEL ASEGURADO'. Citá la ref de cada dato."
            ),
            args_model=BuscarCondicionesArgs,
            handler=partial(
                h_buscar_condiciones, retriever=retriever, db=db, permitidas=permitidas
            ),
        ),
        ToolSpec(
            name="estado_siniestro",
            description=(
                "Lista los siniestros (reclamos) de una póliza con su número, fecha, tipo, "
                "estado y qué falta. Úsala cuando el cliente pregunta cómo va su reclamo o si "
                "ya hizo una denuncia. Para iniciar una no hace falta: "
                "iniciar_denuncia_siniestro ya evita duplicados."
            ),
            args_model=EstadoSiniestroArgs,
            handler=partial(h_estado_siniestro, db=db, permitidas=permitidas),
        ),
        ToolSpec(
            name="iniciar_denuncia_siniestro",
            description=(
                "Inicia la denuncia de un siniestro. Queda PENDIENTE DE APROBACIÓN de un "
                "operador: nunca digas que está aprobada o registrada en firme. Úsala solo si "
                "el cliente pide hacer la denuncia y dio la fecha y qué pasó. Si se repite para "
                "el mismo hecho, no se crea otra: regresa duplicado_evitado = true."
            ),
            args_model=IniciarDenunciaArgs,
            handler=partial(h_iniciar_denuncia, db=db, permitidas=permitidas),
            needs_request_id=True,
        ),
    ]
    if permitidas is not None:
        specs.append(
            ToolSpec(
                name="listar_mis_polizas",
                description=(
                    "Las pólizas del cliente que inició sesión: número, vehículo (modelo y "
                    "patente), plan y si está vigente. Úsala cuando el cliente habla de 'mi "
                    "póliza' o 'mi auto' sin dar el número. No tiene argumentos."
                ),
                args_model=ListarMisPolizasArgs,
                handler=partial(h_listar_mis_polizas, db=db, permitidas=permitidas),
            )
        )
    return specs
