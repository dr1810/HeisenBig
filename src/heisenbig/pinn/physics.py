"""Manufactured-solution heat-transport problem (normalised 1-D slab).

PDE
    T_t = chi * T_xx + S(x, t),            (x, t) in (0, 1) x (0, 1]
IC
    T(x, 0) = sin(pi x)
BC (Dirichlet, homogeneous)
    T(0, t) = T(1, t) = 0

Manufactured solution
    T*(x, t) = exp(-t) sin(pi x)
    T*_t     = -exp(-t) sin(pi x)
    T*_xx    = -pi^2 exp(-t) sin(pi x)
    S(x, t)  = T*_t - chi T*_xx = (chi pi^2 - 1) exp(-t) sin(pi x)

All quantities are dimensionless. The functions below are written with ``xp``-agnostic
operations (``sin``, ``exp`` dispatch on NumPy arrays; :func:`torch_residual` covers torch
tensors), so the same formulas serve data generation and, later, PINN training.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

DTYPE = np.float64  # one precision for every generated array and stored column


@dataclass(frozen=True)
class HeatProblem:
    """Parameters of the normalised heat-transport surrogate."""

    chi: float = 0.1          # thermal diffusivity (normalised); must be > 0
    x_min: float = 0.0
    x_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0

    def __post_init__(self):
        if not self.chi > 0:
            raise ValueError(f"chi must be > 0, got {self.chi}")
        if not (self.x_min < self.x_max and self.t_min < self.t_max):
            raise ValueError("domain bounds must satisfy min < max")
        if (self.x_min, self.x_max) != (0.0, 1.0):
            # sin(pi x) vanishes only at integer x; the homogeneous Dirichlet data assume [0, 1].
            raise ValueError("the manufactured solution assumes x in [0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)

    # --- exact solution and its derivatives --------------------------------------

    @staticmethod
    def exact(x, t):
        """T*(x, t) = exp(-t) sin(pi x)."""
        x, t = _as_arrays(x, t)
        return np.exp(-t) * np.sin(np.pi * x)

    @staticmethod
    def exact_t(x, t):
        x, t = _as_arrays(x, t)
        return -np.exp(-t) * np.sin(np.pi * x)

    @staticmethod
    def exact_x(x, t):
        x, t = _as_arrays(x, t)
        return np.pi * np.exp(-t) * np.cos(np.pi * x)

    @staticmethod
    def exact_xx(x, t):
        x, t = _as_arrays(x, t)
        return -(np.pi ** 2) * np.exp(-t) * np.sin(np.pi * x)

    def source(self, x, t):
        """S(x, t) = (chi pi^2 - 1) exp(-t) sin(pi x), so that T* solves the PDE exactly."""
        x, t = _as_arrays(x, t)
        return (self.chi * np.pi ** 2 - 1.0) * np.exp(-t) * np.sin(np.pi * x)

    # --- initial and boundary data ------------------------------------------------

    @staticmethod
    def initial_condition(x):
        """T(x, 0) = sin(pi x)."""
        return np.sin(np.pi * np.asarray(x, dtype=DTYPE))

    @staticmethod
    def boundary_condition(x, t):
        """Dirichlet value at x in {0, 1}: T*(0, t) = T*(1, t) = 0."""
        x, t = _as_arrays(x, t)
        # sin(pi * 1.0) is 1.2e-16 in floating point; the boundary value is exactly 0.
        return np.zeros(np.broadcast(x, t).shape, dtype=DTYPE)

    # --- residuals ----------------------------------------------------------------

    def residual(self, T_t, T_xx, x, t):
        """PDE residual r = T_t - chi T_xx - S for given derivative values."""
        return np.asarray(T_t, DTYPE) - self.chi * np.asarray(T_xx, DTYPE) - self.source(x, t)

    def exact_residual(self, x, t):
        """Residual of the analytic solution, using analytic derivatives (should be ~eps)."""
        return self.residual(self.exact_t(x, t), self.exact_xx(x, t), x, t)

    def fd_residual(self, x, t, h: float = 1e-4, k: float = 1e-5):
        """Residual of T* using central finite differences (independent of the derivative code)."""
        x, t = _as_arrays(x, t)
        T = self.exact
        T_t = (T(x, t + k) - T(x, t - k)) / (2 * k)
        T_xx = (T(x + h, t) - 2 * T(x, t) + T(x - h, t)) / h ** 2
        return self.residual(T_t, T_xx, x, t)

    def torch_source(self, x, t):
        """S(x, t) for torch tensors (same formula as :meth:`source`)."""
        import torch

        return (self.chi * torch.pi ** 2 - 1.0) * torch.exp(-t) * torch.sin(torch.pi * x)

    def torch_residual(self, model, x, t, create_graph: bool = True):
        """Autograd residual r = T_t - chi T_xx - S of a torch callable ``model(x, t) -> T``.

        ``x`` and ``t`` are column tensors; they are cloned with ``requires_grad``.
        """
        d = torch_derivatives(model, x, t, create_graph=create_graph)
        r = d["T_t"] - self.chi * d["T_xx"] - self.torch_source(d["x"], d["t"])
        return r if create_graph else r.detach()


def torch_derivatives(model, x, t, create_graph: bool = True) -> dict:
    """T, T_t, T_x, T_xx of ``model(x, t)`` by automatic differentiation.

    ``create_graph=True`` keeps the graph so a loss built from the derivatives can be
    back-propagated (training); evaluation can pass False to save memory. The second derivative
    always needs the graph of T_x, so that one is built either way.
    """
    import torch

    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    T = model(x, t)
    ones = torch.ones_like(T)
    T_t, T_x = torch.autograd.grad(T, (t, x), ones, create_graph=True)
    T_xx = torch.autograd.grad(T_x, x, torch.ones_like(T_x), create_graph=create_graph)[0]
    if not create_graph:
        T, T_t, T_x = T.detach(), T_t.detach(), T_x.detach()
    return {"x": x, "t": t, "T": T, "T_t": T_t, "T_x": T_x, "T_xx": T_xx}


def _as_arrays(x, t):
    return np.asarray(x, dtype=DTYPE), np.asarray(t, dtype=DTYPE)
