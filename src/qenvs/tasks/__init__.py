"""Task modules register themselves on import; add new modules here."""

from qenvs.tasks import (
    cross_resonance,
    dicke,
    dicke_local,
    lambda_system,
    landau_zener,
    qubit,
    qubit_battery,
    rewind,
    transmon,
)

__all__ = [
    "cross_resonance",
    "dicke",
    "dicke_local",
    "lambda_system",
    "landau_zener",
    "qubit",
    "qubit_battery",
    "rewind",
    "transmon",
]
