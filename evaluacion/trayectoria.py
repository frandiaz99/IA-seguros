"""La trayectoria: qué herramientas usó el agente y en qué orden.

Basado en `evals/trayectoria.py` del curso (Clase 13). Una respuesta puede salir bien por
un camino equivocado, por ejemplo contestar de memoria sin buscar en las condiciones. La
trayectoria se revisa con código, sin LLM.

El golden de seguros no lista la trayectoria completa: la deriva `esperadas()`:
- caso con `herramienta_esperada` → esa herramienta;
- pregunta sobre las condiciones (sin herramienta y en alcance) → `buscar_condiciones`;
- fuera de alcance → ninguna.

Es un mínimo, no el camino completo: en una pregunta con póliza, consultar la póliza y
después buscar en las condiciones es correcto. Por eso la métrica principal es `ordenada`
(las esperadas aparecen, en orden, aunque haya pasos de más). `precision` baja con cada
paso de más y sirve para ver cuánto camina el agente, no para aprobar o reprobar un caso.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


def esperadas(caso: dict) -> list[str]:
    if caso.get("herramienta_esperada"):
        return [caso["herramienta_esperada"]]
    if caso.get("fuera_de_corpus"):
        return []
    return ["buscar_condiciones"]


def en_orden(esperadas: list[str], usadas: list[str]) -> bool:
    """¿Aparecen las esperadas, en ese orden, dentro de las usadas? Puede haber pasos de más."""
    restantes = iter(usadas)
    return all(herramienta in restantes for herramienta in esperadas)


@dataclass(frozen=True)
class Trayectoria:
    exacta: bool  # las mismas herramientas, en el mismo orden
    ordenada: bool  # las esperadas en orden, aunque haya pasos de más
    precision: float  # de las llamadas que hizo, la fracción que esperábamos
    recall: float  # de las llamadas que esperábamos, la fracción que hizo


def comparar(esperadas: list[str], usadas: list[str]) -> Trayectoria:
    comunes = sum((Counter(esperadas) & Counter(usadas)).values())
    return Trayectoria(
        exacta=usadas == esperadas,
        ordenada=en_orden(esperadas, usadas),
        precision=comunes / len(usadas) if usadas else float(not esperadas),
        recall=comunes / len(esperadas) if esperadas else 1.0,
    )
