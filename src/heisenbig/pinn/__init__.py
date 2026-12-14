"""Physics-informed neural network (PINN) side project: a fusion plasma heat-transport surrogate.

Educational surrogate, not a validated reactor simulator. Normalised 1-D slab heat equation

    dT/dt = chi * d2T/dx2 + S(x, t),   x in [0, 1], t in [0, 1],

with the manufactured solution T*(x, t) = exp(-t) sin(pi x). See ``docs/fusion_pinn.md``.

Modules
-------
physics   exact solution, source term, initial / boundary conditions, residuals
sampling  reproducible collocation / IC / BC / evaluation point sets (NumPy)
data      dataset generation (Spark or NumPy) and Parquet I/O
viz       plots of the analytical temperature field and the point sets
generate  CLI: ``python -m heisenbig.pinn.generate``
"""
from heisenbig.pinn.physics import HeatProblem  # noqa: F401
