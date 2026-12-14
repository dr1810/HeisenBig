"""Generate the PINN datasets and figures.

    docker compose exec dev python -m heisenbig.pinn.generate --quick
    docker compose exec dev python -m heisenbig.pinn.generate --engine spark --n-collocation 1000000

Outputs go to ``data/processed/pinn/<name>/`` (``quick`` or ``full`` by default); see
:mod:`heisenbig.pinn.data` for the layout. Figures go to ``<out>/figures/``.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from heisenbig.pinn import data, viz
from heisenbig.pinn.physics import HeatProblem
from heisenbig.pinn.sampling import METHODS, PointConfig


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small point counts for a fast check")
    ap.add_argument("--out", type=Path, default=None, help="output dir (default data/processed/pinn/<quick|full>)")
    ap.add_argument("--engine", choices=data.ENGINES, default="auto")
    ap.add_argument("--chi", type=float, default=0.1, help="thermal diffusivity (normalised)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", choices=METHODS, default="uniform")
    ap.add_argument("--n-collocation", type=int)
    ap.add_argument("--n-ic", type=int)
    ap.add_argument("--n-bc", type=int)
    ap.add_argument("--n-test", type=int)
    ap.add_argument("--n-data", type=int, help="sparse labelled interior points")
    ap.add_argument("--n-val", type=int)
    ap.add_argument("--data-noise", type=float, help="Gaussian noise std on the data labels")
    ap.add_argument("--data-t-max", type=float, help="observations only for t <= this")
    ap.add_argument("--grid-nx", type=int)
    ap.add_argument("--grid-nt", type=int)
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    overrides = {k: v for k, v in dict(
        n_collocation=a.n_collocation, n_ic=a.n_ic, n_bc=a.n_bc, n_test=a.n_test,
        n_data=a.n_data, n_val=a.n_val, data_noise=a.data_noise, data_t_max=a.data_t_max,
        grid_nx=a.grid_nx, grid_nt=a.grid_nt, chunk_size=a.chunk_size).items() if v is not None}
    overrides.update(seed=a.seed, method=a.method)
    cfg = PointConfig.quick(**overrides) if a.quick else PointConfig(**overrides)
    problem = HeatProblem(chi=a.chi)
    out = a.out or Path("data/processed/pinn") / ("quick" if a.quick else "full")

    meta = data.generate(cfg, problem, out, engine=a.engine)
    if not a.no_figures:
        viz.plot_exact_field(problem, out / "figures/exact_field.png")
        frames = {k: data.load(out, k) for k in ("collocation", "ic", "bc", "data", "test")}
        viz.plot_points(frames, problem, out / "figures/points.png")
    print(json.dumps({k: meta[k] for k in ("engine", "engine_note", "counts", "seconds", "checks")}, indent=2))
    print(f"wrote {out}")
    return meta


if __name__ == "__main__":
    main()
