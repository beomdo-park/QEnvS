"""Certified upper bound for the unitary-rewind task without joint processing.

A controller with 3 calls receives four qubits (the input, then the three returned ones) and
sends four (three into the calls, one into the test). Its Choi operator ``C`` lives on these
eight lines, in time order ``A1 B1 A2 B2 A3 B3 A4 B4``, and its pass probability is
``tr(Omega C)``. A line is written in a basis in which ``Omega`` is invariant under one SU(2) on
all received and another one on all sent lines, and in which partial transposition of a line
flips the sign of its Pauli matrices.

Without joint processing every received qubit starts a group, every other quantum system of the
controller belongs to one group, and only classical results pass between groups. Every classical
branch then follows a *route*: sent qubit ``i`` comes from the group of received qubit
``route[i] <= i``. The branch is a product over groups, so its partial transpose over any union of
groups is positive.

The certificate is a pair ``Y``, ``Z`` with, for every route,

    Y - Omega - sum_cut (partial transpose of Z[route, cut]) >= 0,   Z[route, cut] >= 0,

where ``Y`` has the same value ``bound`` on every causal controller. Then
``tr(Omega C) <= tr(Y C) = bound`` for any sum of branches.

:func:`check_rewind_certificate` rebuilds every matrix and tests all inequalities with NumPy
eigenvalues. No semidefinite solver is involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from importlib import resources
from itertools import combinations, product

import numpy as np

REWIND_NO_JOINT_BOUND = 0.830971
"""Certified bound of the 3-call task without joint processing, rounded up."""

N_LINES = 8
SCALE = 10**11  # the stored integers are coefficients times SCALE

_PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
_TWIST = np.array([[0.0, 1.0], [-1.0, 0.0]])


def icosahedral_rotations() -> np.ndarray:
    """The 60 icosahedral rotations as SU(2) matrices, shape ``(60, 2, 2)``.

    With both signs they are the 120 unit icosians, a spherical 11-design on the unit
    quaternions: averages of polynomials up to degree 11 equal the Haar average.
    """
    phi = (1 + 5**0.5) / 2
    quats = [tuple(2.0 * (i == j) for j in range(4)) for i in range(4)]
    quats += [(1.0, *s) for s in product((1.0, -1.0), repeat=3)]
    even = [(0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2), (1, 0, 3, 2), (1, 2, 0, 3), (1, 3, 2, 0)]
    even += [(2, 0, 1, 3), (2, 1, 3, 0), (2, 3, 0, 1), (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0)]
    for p in even:
        for a, b in product((1.0, -1.0), repeat=2):
            v = (0.0, 1.0, a * phi, b / phi)
            quats.append(tuple(v[i] for i in p))
    q = np.array(quats) / 2
    return q[:, 0, None, None] * np.eye(2) - 1j * np.einsum("nk,kij->nij", q[:, 1:], _PAULI)


def routes() -> list[tuple[int, ...]]:
    """The 24 ways to assign each of four sent qubits to a qubit received before it."""
    return list(product(*(range(i + 1) for i in range(N_LINES // 2))))


def route_cuts(route: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Lines on the transposed side for the 7 nontrivial splits of the groups of ``route``."""
    groups = [[2 * j] + [2 * i + 1 for i, r in enumerate(route) if r == j] for j in range(4)]
    return [
        tuple(sorted(line for j in range(4) if mask >> j & 1 for line in groups[j]))
        for mask in range(2, 16, 2)
    ]


def _contractions(lines: tuple[int, ...]) -> list[tuple[tuple[int, ...], np.ndarray]]:
    """Rotation-invariant Pauli operators on ``lines``: dots, products of dots, triple products.

    Returns ``(support, matrix)`` pairs on all eight lines.
    """

    def string(ops: dict[int, np.ndarray]) -> np.ndarray:
        return reduce(np.kron, [ops.get(k, np.eye(2)) for k in range(N_LINES)])

    def dot(i: int, j: int) -> np.ndarray:
        return sum(string({i: s, j: s}) for s in _PAULI)

    out = [((), np.eye(2**N_LINES))]
    out += [((i, j), dot(i, j)) for i, j in combinations(lines, 2)]
    a, b, c, d = lines
    out += [(lines, dot(*p) @ dot(*q)) for p, q in (((a, b), (c, d)), ((a, c), (b, d)))]
    out += [(lines, dot(a, d) @ dot(b, c))]
    for t in combinations(lines, 3):
        x, y, z = _PAULI
        perms = ((x, y, z, 1), (y, z, x, 1), (z, x, y, 1), (y, x, z, -1), (x, z, y, -1))
        perms += ((z, y, x, -1),)
        out.append((t, sum(s * string(dict(zip(t, p, strict=True))) for *p, s in perms)))
    return out


def basis() -> tuple[list[tuple[int, ...]], np.ndarray]:
    """The 116 real invariant operators: supports and matrices ``(116, 256, 256)``."""
    received, sent = _contractions((0, 2, 4, 6)), _contractions((1, 3, 5, 7))
    supports, ops = [], []
    for (s, x), (t, y) in product(received, sent):
        if (len(s) == 3) == (len(t) == 3):
            supports.append(tuple(sorted(s + t)))
            ops.append((x @ y).real)
    return supports, np.array(ops)


def performance_operator() -> np.ndarray:
    """``Omega`` with ``tr(Omega C)`` = pass probability averaged over all rotations."""
    vecs = []
    for u in icosahedral_rotations():
        # pairs (received, sent): the test joins A1 with B4, call t joins A(t+1) with B(t)
        pairs = reduce(np.kron, [u.conj() @ _TWIST] * 4).reshape((2,) * 8)
        vecs.append(pairs.transpose(0, 5, 1, 6, 2, 7, 3, 4).ravel() / 2)
    v = np.array(vecs)
    return (v.T @ v.conj() / len(v)).real


def choi_operator(unitaries: np.ndarray) -> np.ndarray:
    """Choi operator of a controller given by four unitaries on (qubit, memory)."""
    d = unitaries.shape[-1]
    m = d // 2
    x = np.zeros((1, 1, m), complex)  # (received history, sent history, memory)
    x[0, 0, 0] = 1
    hist = 1
    for w in np.asarray(unitaries):
        w4 = w.reshape(2, m, 2, m)
        x = np.einsum("bnam,hkm->hakbn", w4, x.reshape(hist, hist, m))
        hist *= 2
        x = x.reshape(hist, hist, m)
    twist = reduce(np.kron, [_TWIST] * 4)
    y = np.einsum("kl,hln->hkn", twist.T, x).reshape((2,) * 8 + (m,))
    y = y.transpose(0, 4, 1, 5, 2, 6, 3, 7, 8).reshape(2**N_LINES, m)
    return y @ y.conj().T


@dataclass(frozen=True)
class CertificateReport:
    """Result of :func:`check_rewind_certificate`."""

    bound: float
    min_eigenvalue: float
    n_inequalities: int

    @property
    def valid(self) -> bool:
        """Whether every inequality holds with a margin above rounding errors."""
        return self.min_eigenvalue > 1e-12


def load_rewind_certificate() -> tuple[np.ndarray, np.ndarray]:
    """Coefficients ``Y`` of shape ``(116,)`` and ``Z`` of shape ``(24, 7, 116)``."""
    path = resources.files("qenvs") / "data" / "rewind_t3_no_joint.npz"
    with path.open("rb") as f, np.load(f) as z:
        return z["Y"] / SCALE, z["Z"] / SCALE


def check_rewind_certificate(y: np.ndarray, z: np.ndarray) -> CertificateReport:
    """Test every inequality of a certificate; see the module documentation."""
    supports, ops = basis()
    causal = np.array([not s or s[-1] % 2 == 0 for s in supports])
    if np.any(y[~causal] != 0):
        msg = "Y must have the same value on every causal controller"
        raise ValueError(msg)
    flat = ops.reshape(len(ops), -1)
    shape = (2**N_LINES, 2**N_LINES)
    rest = (y @ flat).reshape(shape) - performance_operator()
    low, count = np.inf, 0
    for route, z_route in zip(routes(), z, strict=True):
        cuts = route_cuts(route)
        signs = np.array([[(-1) ** len(set(c) & set(s)) for s in supports] for c in cuts])
        mats = [(row @ flat).reshape(shape) for row in z_route]
        mats.append(rest - ((signs * z_route).sum(0) @ flat).reshape(shape))
        low = min(low, *(np.linalg.eigvalsh(m)[0] for m in mats))
        count += len(mats)
    # causal operators other than the identity have value 0, and tr(C) = 2**4
    return CertificateReport(float(y[0] * 2 ** (N_LINES // 2)), float(low), count)
