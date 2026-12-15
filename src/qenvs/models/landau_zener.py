"""Landau-Zener model: a fixed avoided crossing driven through its energy bias.

Dimensionless Hamiltonian (``hbar = 1``)

    H(t) = (delta / 2) sigma_x + eps(t) sigma_z / 2

with ``sigma_z = diag(1, -1)``: index 0 is the lower diabatic state for ``eps < 0`` and index 1
for ``eps > 0`` (index 1 is the excited state of the bare qubit, see AGENTS.md rule 4). The
coupling ``delta`` (the minimum gap) is fixed and the control is the bias ``eps(t)``. Energies
are in units of the reference gap (``delta = 1``), times in its inverse.

The optional second control ``sigma_y / 2`` is the operator counterdiabatic driving needs: for a
sweep ``eps(t)`` the exact amplitude is :func:`counterdiabatic_amplitude`.

Analytic references (checked in ``qenvs.validation.landau_zener``):

* Asymptotic Landau-Zener, ``eps = v t`` over an infinite range: the probability of staying in
  the diabatic state is ``exp(-pi delta^2 / (2 v))``.
* Static bias from the diabatic state: ``P_flip(t) = delta^2 / W^2 sin^2(W t / 2)``,
  ``W^2 = delta^2 + eps^2``.
* Bounded minimum time for ``|eps| <= B`` (Hegerfeldt 2013): :func:`bounded_pulse_times`.
* Counterdiabatic driving: a sweep plus :func:`counterdiabatic_amplitude` follows the
  instantaneous ground state exactly (Berry 2009).

Randomisable parameter (:meth:`LandauZener.parameter_specs`): the gap ``delta`` only.
"""

from __future__ import annotations

import math
from typing import ClassVar

import dynamiqs as dq
import jax.numpy as jnp
from dynamiqs import QArray

from qenvs.models.base import DISSIPATION, STRUCTURAL, Model, ParameterSpec


def counterdiabatic_amplitude(delta: float, epsilon: float, epsilon_rate: float) -> float:
    """Amplitude of the ``sigma_y / 2`` control that cancels non-adiabatic transitions.

    ``-delta eps' / (delta^2 + eps^2)`` for a bias ``epsilon`` that changes at rate
    ``epsilon_rate``. Exact for continuous, unclipped control.
    """
    return -delta * epsilon_rate / (delta**2 + epsilon**2)


def bounded_pulse_times(delta: float, bound: float) -> tuple[float, float]:
    """Durations ``(t1, t2)`` of the time-optimal bounded sweep ``+B, 0, -B``.

    Hegerfeldt, Phys. Rev. Lett. 111, 260501 (2013), Eqs. 23 and 24, in the notation of this
    model, for the ground-state transfer from ``eps = -B`` to ``eps = +B`` (``B >= delta > 0``).
    The pulse is ``eps = +B`` for ``t1``, ``0`` for ``t2``, ``-B`` for ``t1``; the minimum time
    is ``2 t1 + t2``.
    """
    if not 0.0 < delta <= bound:
        msg = f"the bounded pulse needs 0 < delta <= bound, got delta={delta}, bound={bound}"
        raise ValueError(msg)
    w = math.sqrt(bound**2 + delta**2)
    t1 = 2.0 / w * math.asin(math.sqrt(w**2 / (4.0 * bound**2)))
    t2 = (2.0 / delta) * math.atan(
        (bound**2 - delta**2) / (delta * math.sqrt(3 * bound**2 - delta**2))
    )
    return t1, t2


class LandauZener(Model):
    """Two-level avoided crossing with the bias as the control.

    Attributes:
        delta: minimum gap, ``>= 0``.
        gamma_phi: pure dephasing rate in the diabatic basis (0 = none).
        initial_angle: polar angle ``a`` of the initial state ``cos(a/2) |0> - sin(a/2) |1>``.
            ``0`` is the diabatic state ``|0>``; ``arctan(delta / eps0)`` is the ground state at
            ``eps = -eps0``. It is a stored number, not a function of the current ``delta``.
        y_control: add the second control operator ``sigma_y / 2``.
    """

    delta: float = 1.0
    gamma_phi: float = 0.0
    initial_angle: float = 0.0
    y_control: bool = False

    non_parameters: ClassVar[dict[str, str]] = {
        "gamma_phi": DISSIPATION,
        "initial_angle": (
            f"{STRUCTURAL}; it is a stored number so that the endpoints stay those of the nominal "
            "device while only the dynamics changes under randomisation"
        ),
        "y_control": STRUCTURAL,
    }

    def __check_init__(self) -> None:
        if isinstance(self.delta, float) and self.delta < 0:
            msg = f"delta must be >= 0, got {self.delta!r}"
            raise ValueError(msg)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        """``delta``: ``[0, inf)``, reference width 0.05.

        The width is 5% of the reference gap, a calibration drift of the avoided-crossing
        coupling; units are those of the model (``delta = 1``).
        """
        return {"delta": ParameterSpec("delta0", (0.0, float("inf")), 0.05)}

    @property
    def dim(self) -> int:
        return 2

    def drift(self) -> QArray:
        return 0.5 * self.delta * dq.sigmax()

    def controls(self) -> list[QArray]:
        ops = [0.5 * dq.sigmaz()]
        if self.y_control:
            ops.append(0.5 * dq.sigmay())
        return ops

    def jump_ops(self) -> list[QArray]:
        if self.gamma_phi > 0:
            return [jnp.sqrt(self.gamma_phi / 2.0) * dq.sigmaz()]
        return []

    def _ket(self, angle: float | jnp.ndarray) -> QArray:
        return jnp.cos(angle / 2.0) * dq.basis(2, 0) - jnp.sin(angle / 2.0) * dq.basis(2, 1)

    def initial_state(self) -> QArray:
        ket = self._ket(self.initial_angle)
        return ket.todm() if self.is_open else ket

    def ground_state(self, epsilon: float) -> QArray:
        """Ket of the lower eigenstate of ``H`` at the constant bias ``epsilon`` (no control)."""
        return self._ket(jnp.arctan2(self.delta, -epsilon))

    def observables(self) -> dict[str, QArray]:
        return {
            "p1": dq.basis(2, 1).todm(),
            "sx": dq.sigmax(),
            "sy": dq.sigmay(),
            "sz": dq.sigmaz(),
        }
