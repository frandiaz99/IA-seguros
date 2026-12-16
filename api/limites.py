"""Límite de uso por ventana deslizante, en memoria.

Cada consulta al agente gasta cuota del LLM. El proyecto pide la URL pública "con límite de
uso o token": acá van las dos cosas. Anónimo: pocas consultas por IP. Con sesión: más, por
usuario. En memoria alcanza para una instancia; con varias haría falta algo compartido
(Redis, la base).
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable
from threading import Lock

CONSULTAS_ANONIMO = 10  # por hora y por IP
CONSULTAS_USUARIO = 60  # por hora y por usuario


class LimiteDeUso:
    def __init__(
        self, maximo: int, ventana_s: float = 3600, reloj: Callable[[], float] = time.monotonic
    ) -> None:
        self.maximo = maximo
        self.ventana_s = ventana_s
        self.reloj = reloj
        self._usos: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def permitir(self, clave: str) -> bool:
        """Registra un uso y dice si entra en la cuota de `clave`."""
        ahora = self.reloj()
        with self._lock:
            usos = self._usos[clave]
            while usos and ahora - usos[0] >= self.ventana_s:
                usos.popleft()
            if len(usos) >= self.maximo:
                return False
            usos.append(ahora)
            return True
