"""Componente bidireccional de Streamlit para la presentación de estímulos CPT-II."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).parent.resolve()

_cpt_runner_component = components.declare_component(
    "cpt_ii_runner",
    path=str(_COMPONENT_DIR),
)


def cpt_ii_runner(
    trials: list[dict[str, Any]],
    participant_id: str,
    mode_label: str,
    key: str | None = None,
) -> dict[str, Any] | None:
    """Renderiza el runner de estímulos CPT-II con precisión de milisegundos.

    Retorna None mientras la prueba está en curso, o un diccionario con
    `status`, `assessment_duration_ms` y `results` al finalizar.
    """
    return _cpt_runner_component(
        trials=trials,
        participant_id=participant_id,
        mode_label=mode_label,
        default=None,
        key=key,
    )
