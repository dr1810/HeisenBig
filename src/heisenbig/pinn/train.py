"""Train a PINN or a data-only baseline on the Phase-1 datasets.

    docker compose exec dev python -m heisenbig.pinn.train --data data/processed/pinn/full \
        --mode pinn --epochs 2000 --out data/processed/pinn/runs/pinn

Loss (every term configurable and logged)::

    L = lambda_pde * mean(r^2)                  r = T_t - chi T_xx - S on collocation points
      + lambda_ic  * mean((T(x,0) - sin(pi x))^2)
      + lambda_bc  * mean((T(0|1,t) - 0)^2)
      + lambda_data* mean((T - T_obs)^2)        sparse labelled interior points

``mode="data"`` is the baseline: the same network, data and optimiser, with lambda_pde = 0
(it still sees the IC/BC/data labels). ``mode="pinn"`` adds the PDE term.

One epoch is one pass over the collocation points in mini-batches; IC, BC and data points
are small and used in full at every step. The baseline runs the same number of steps.
The best checkpoint is chosen by the relative L2 error on the ``val`` split; the ``eval``
split is only used by :func:`evaluate` after training.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch

from heisenbig.pinn import data as pdata
from heisenbig.pinn.model import MLP
from heisenbig.pinn.physics import HeatProblem, torch_derivatives

log = logging.getLogger(__name__)

MODES = ("pinn", "data")
SCHEDULERS = ("none", "cosine", "step", "plateau")
DTYPES = {"float32": torch.float32, "float64": torch.float64}
LOSS_TERMS = ("pde", "ic", "bc", "data")


class NonFiniteError(RuntimeError):
    """Raised when a loss or a gradient becomes NaN/inf."""


@dataclass
class TrainConfig:
    mode: str = "pinn"
    # model
    hidden: int = 64
    layers: int = 4
    activation: str = "tanh"
    # optimisation
    epochs: int = 1000
    lr: float = 1e-3
    batch_size: int = 2048           # collocation points per step
    scheduler: str = "cosine"        # none | cosine | step | plateau
    lr_min: float = 1e-5             # cosine floor
    step_size: int = 500             # StepLR
    gamma: float = 0.5               # StepLR / plateau factor
    patience: int = 10               # plateau, in evaluations
    grad_clip: float | None = 1.0    # max global grad norm; None disables
    resample: bool = False           # fresh uniform collocation points every epoch
    # loss weights
    lambda_pde: float = 1.0
    lambda_ic: float = 1.0
    lambda_bc: float = 1.0
    lambda_data: float = 1.0
    # bookkeeping
    eval_every: int = 25             # epochs between validation passes
    seed: int = 0
    device: str = "auto"             # auto | cpu | cuda
    dtype: str = "float32"
    threads: int | None = None       # torch CPU threads; None = torch default
    max_minutes: float | None = None # wall-clock budget; the run is marked stopped_early
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.scheduler not in SCHEDULERS:
            raise ValueError(f"scheduler must be one of {SCHEDULERS}")
        if self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {tuple(DTYPES)}")
        if self.mode == "data":
            self.lambda_pde = 0.0
        if min(self.lambda_pde, self.lambda_ic, self.lambda_bc, self.lambda_data) < 0:
            raise ValueError("loss weights must be >= 0")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def weights(self) -> dict:
        return {k: getattr(self, f"lambda_{k}") for k in LOSS_TERMS}


# --- helpers -------------------------------------------------------------------

def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: TrainConfig, problem: HeatProblem) -> MLP:
    return MLP(cfg.hidden, cfg.layers, cfg.activation,
               (problem.x_min, problem.x_max), (problem.t_min, problem.t_max))


def _col(df, name, device, dtype) -> torch.Tensor:
    return torch.as_tensor(df[name].to_numpy(), dtype=dtype, device=device).reshape(-1, 1)


def load_tensors(data_dir, split: str, device, dtype) -> dict:
    """{kind: {"x", "t", "y"?, "source"}} for every kind of one split."""
    out = {}
    for kind, df in pdata.load_split(data_dir, split).items():
        d = {"x": _col(df, "x", device, dtype), "t": _col(df, "t", device, dtype),
             "source": _col(df, "source", device, dtype)}
        for label in ("T_target", "T_exact"):
            if label in df:
                d["y"] = _col(df, label, device, dtype)
        out[kind] = d
    return out


def problem_from_data(data_dir) -> HeatProblem:
    meta = json.loads((Path(data_dir) / "metadata.json").read_text())
    return HeatProblem(**meta["problem"])


# --- losses ----------------------------------------------------------------------

def loss_terms(model, problem: HeatProblem, batch: dict, cfg: TrainConfig) -> dict:
    """Unweighted loss components; a term with weight 0 is skipped (value None)."""
    w = cfg.weights()
    out = {}
    if w["pde"] > 0:
        x, t = batch["collocation"]
        r = problem.torch_residual(model, x, t, create_graph=True)
        out["pde"] = (r ** 2).mean()
    else:
        out["pde"] = None
    for k in ("ic", "bc", "data"):
        if w[k] > 0 and k in batch:
            x, t, y = batch[k]
            out[k] = ((model(x, t) - y) ** 2).mean()
        else:
            out[k] = None
    total = sum(w[k] * v for k, v in out.items() if v is not None)
    out["total"] = total
    return out


def _grad_norm(model) -> torch.Tensor:
    grads = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(grads)) if grads else torch.tensor(0.0)


# --- evaluation ------------------------------------------------------------------

@torch.no_grad()
def _predict(model, x, t, chunk=16384):
    return torch.cat([model(x[i:i + chunk], t[i:i + chunk]) for i in range(0, len(x), chunk)])


def _residual(model, problem, x, t, chunk=8192):
    out = []
    for i in range(0, len(x), chunk):
        with torch.enable_grad():
            out.append(problem.torch_residual(model, x[i:i + chunk], t[i:i + chunk], create_graph=False).detach())
    return torch.cat(out) if out else torch.zeros(0, 1)


def evaluate(model, problem: HeatProblem, pts: dict, boundary_n: int = 201) -> dict:
    """Metrics against T* on a labelled point set (val, eval grid or eval test).

    mse, rel_l2 = ||T - T*|| / ||T*||, max_abs; residual_rms/mse of the PDE on the interior
    points; bc_mse on x = 0, 1 at ``boundary_n`` times; ic_mse on ``boundary_n`` points at t = 0.
    """
    model.eval()
    x, t, y = pts["x"], pts["t"], pts["y"]
    pred = _predict(model, x, t)
    err = pred - y
    lo, hi = problem.x_min, problem.x_max
    interior = ((x > lo) & (x < hi) & (t > problem.t_min)).reshape(-1)
    r = _residual(model, problem, x[interior], t[interior])
    ref = dict(device=x.device, dtype=x.dtype)
    tb = torch.linspace(problem.t_min, problem.t_max, boundary_n, **ref).reshape(-1, 1)
    xb = torch.cat([torch.full_like(tb, lo), torch.full_like(tb, hi)])
    bc = _predict(model, xb, torch.cat([tb, tb]))
    xi = torch.linspace(lo, hi, boundary_n, **ref).reshape(-1, 1)
    ic = _predict(model, xi, torch.full_like(xi, problem.t_min)) - torch.sin(torch.pi * xi)
    model.train()
    return {
        "mse": float((err ** 2).mean()),
        "rel_l2": float(err.norm() / y.norm()),
        "max_abs": float(err.abs().max()),
        "residual_mse": float((r ** 2).mean()),
        "residual_rms": float((r ** 2).mean().sqrt()),
        "bc_mse": float((bc ** 2).mean()),
        "ic_mse": float((ic ** 2).mean()),
        "n_points": int(len(x)),
    }


# --- checkpoints -----------------------------------------------------------------

def save_checkpoint(path, model, optimizer, scheduler, cfg: TrainConfig, problem: HeatProblem, epoch: int,
                    history: dict, best: dict | None, generator: torch.Generator | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(), "model_hparams": model.hparams,
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "config": cfg.to_dict(), "problem": problem.to_dict(), "epoch": epoch,
        "history": history, "best": best,
        "torch_rng": torch.get_rng_state(),
        "generator": generator.get_state() if generator is not None else None,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path, device="cpu") -> tuple[MLP, dict]:
    """Rebuild the model from a checkpoint; returns (model, raw state)."""
    state = torch.load(path, map_location=device, weights_only=False)
    dtype = DTYPES[state["config"]["dtype"]]
    # cast before loading, or float64 weights would pass through float32 parameters
    model = MLP(**state["model_hparams"]).to(device=device, dtype=dtype)
    model.load_state_dict(state["model"])
    return model, state


def _make_scheduler(opt, cfg: TrainConfig):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr_min)
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.step_size, gamma=cfg.gamma)
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=cfg.gamma, patience=cfg.patience)
    return None


# --- training ----------------------------------------------------------------------

def train(cfg: TrainConfig, data_dir, out_dir, resume: str | Path | None = None) -> dict:
    """Train one model; writes checkpoints, history and metrics to ``out_dir``. Returns metrics."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device, dtype = resolve_device(cfg.device), DTYPES[cfg.dtype]
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    problem = problem_from_data(data_dir)
    seed_everything(cfg.seed)

    model = build_model(cfg, problem).to(device=device, dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = _make_scheduler(opt, cfg)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    train_pts = load_tensors(data_dir, "train", device, dtype)
    val_pts = load_tensors(data_dir, "val", device, dtype)["val"]
    fixed = {k: (train_pts[k]["x"], train_pts[k]["t"], train_pts[k]["y"]) for k in ("ic", "bc", "data")
             if k in train_pts}
    xc, tc = train_pts["collocation"]["x"], train_pts["collocation"]["t"]
    n_coll = len(xc)
    steps_per_epoch = max(1, math.ceil(n_coll / cfg.batch_size))

    history = {"epochs": [], "evals": []}
    best, start_epoch = None, 0
    if resume:
        _, state = load_checkpoint(resume, device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if sched is not None and state["scheduler"]:
            sched.load_state_dict(state["scheduler"])
        history, best, start_epoch = state["history"], state["best"], state["epoch"]
        torch.set_rng_state(state["torch_rng"])
        if state["generator"] is not None:
            gen.set_state(state["generator"])
        log.info("resumed from %s at epoch %d", resume, start_epoch)

    (out_dir / "config.json").write_text(json.dumps(
        {"train": cfg.to_dict(), "problem": problem.to_dict(), "data_dir": str(data_dir),
         "device": str(device), "n_parameters": model.n_parameters(),
         "steps_per_epoch": steps_per_epoch, "torch": torch.__version__}, indent=2))
    log.info("%s: %d params, %d steps/epoch, device %s, %s", cfg.mode, model.n_parameters(),
             steps_per_epoch, device, cfg.dtype)

    t_start = time.perf_counter()
    train_seconds = sum(e["seconds"] for e in history["epochs"])
    stopped_early = False
    epoch = start_epoch
    model.train()
    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        t0 = time.perf_counter()
        if cfg.resample:
            u = torch.rand(n_coll, 2, generator=gen, dtype=torch.float64)
            xs = (problem.x_min + (problem.x_max - problem.x_min) * (1 - u[:, :1])).to(device, dtype)
            ts = (problem.t_min + (problem.t_max - problem.t_min) * (1 - u[:, 1:])).to(device, dtype)
        else:
            xs, ts = xc, tc
        perm = torch.randperm(n_coll, generator=gen).to(device)
        sums = {k: 0.0 for k in (*LOSS_TERMS, "total", "grad_norm")}
        for s in range(steps_per_epoch):
            idx = perm[s * cfg.batch_size:(s + 1) * cfg.batch_size]
            batch = dict(fixed, collocation=(xs[idx], ts[idx]))
            opt.zero_grad(set_to_none=True)
            terms = loss_terms(model, problem, batch, cfg)
            total = terms["total"]
            if not torch.isfinite(total):
                raise NonFiniteError(f"non-finite loss at epoch {epoch} step {s}: "
                                     f"{ {k: (None if v is None else float(v)) for k, v in terms.items()} }")
            total.backward()
            gnorm = _grad_norm(model)
            if not torch.isfinite(gnorm):
                raise NonFiniteError(f"non-finite gradient norm at epoch {epoch} step {s}")
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            for k in LOSS_TERMS:
                if terms[k] is not None:
                    sums[k] += float(terms[k])
            sums["total"] += float(total)
            sums["grad_norm"] += float(gnorm)
        rec = {"epoch": epoch, "lr": opt.param_groups[0]["lr"]}
        for k in (*LOSS_TERMS, "total", "grad_norm"):
            active = k in ("total", "grad_norm") or cfg.weights()[k] > 0
            rec[k] = sums[k] / steps_per_epoch if active else None
        rec["seconds"] = time.perf_counter() - t0
        train_seconds += rec["seconds"]
        history["epochs"].append(rec)

        if sched is not None and cfg.scheduler != "plateau":
            sched.step()

        last = epoch == cfg.epochs
        over_budget = cfg.max_minutes is not None and (time.perf_counter() - t_start) > 60 * cfg.max_minutes
        if epoch % cfg.eval_every == 0 or last or over_budget:
            m = evaluate(model, problem, val_pts)
            m.update(epoch=epoch, train_seconds=train_seconds)
            history["evals"].append(m)
            if sched is not None and cfg.scheduler == "plateau":
                sched.step(m["rel_l2"])
            if best is None or m["rel_l2"] < best["rel_l2"]:
                best = dict(m)
                save_checkpoint(out_dir / "best.pt", model, opt, sched, cfg, problem, epoch, history, best, gen)
            log.info("[%s] epoch %5d  loss %.3e  (pde %s ic %.2e bc %.2e data %.2e)  val relL2 %.3e  res %.2e  "
                     "lr %.1e  %.0fs", cfg.mode, epoch, rec["total"],
                     "—" if rec["pde"] is None else f"{rec['pde']:.2e}", rec["ic"] or 0, rec["bc"] or 0,
                     rec["data"] or 0, m["rel_l2"], m["residual_rms"], rec["lr"], train_seconds)
        if over_budget and not last:
            stopped_early = True
            log.warning("wall-clock budget of %.1f min reached at epoch %d/%d", cfg.max_minutes, epoch, cfg.epochs)
            break

    save_checkpoint(out_dir / "last.pt", model, opt, sched, cfg, problem, epoch, history, best, gen)
    write_history(history, out_dir)
    summary = {"mode": cfg.mode, "epochs_completed": epoch, "epochs_planned": cfg.epochs,
               "stopped_early": stopped_early, "train_seconds": train_seconds,
               "best_val": best, "n_parameters": model.n_parameters()}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def write_history(history: dict, out_dir: Path) -> None:
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    for name, rows in (("history_epochs.csv", history["epochs"]), ("history_evals.csv", history["evals"])):
        if rows:
            with open(out_dir / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


def evaluate_checkpoint(ckpt, data_dir, device="cpu") -> dict:
    """Final metrics of a checkpoint on the held-out eval split (grid and test)."""
    model, state = load_checkpoint(ckpt, device)
    problem = HeatProblem(**state["problem"])
    dtype = DTYPES[state["config"]["dtype"]]
    pts = load_tensors(data_dir, "eval", torch.device(device), dtype)
    return {"epoch": state["epoch"], **{k: evaluate(model, problem, pts[k]) for k in ("grid", "test")}}


# --- CLI ---------------------------------------------------------------------------

def add_config_args(ap: argparse.ArgumentParser) -> None:
    for f in fields(TrainConfig):
        if f.name in ("extra", "mode"):
            continue
        flag = "--" + f.name.replace("_", "-")
        default = f.default
        if f.name == "resample":
            ap.add_argument(flag, action="store_true")
        elif f.name in ("grad_clip", "max_minutes"):
            ap.add_argument(flag, type=float, default=default, help="0 / omit to disable" if f.name == "grad_clip" else None)
        elif f.name == "threads":
            ap.add_argument(flag, type=int, default=default)
        else:
            ap.add_argument(flag, type=type(default), default=default)


def config_from_args(a, mode: str) -> TrainConfig:
    d = {f.name: getattr(a, f.name) for f in fields(TrainConfig) if hasattr(a, f.name)}
    d["mode"] = mode
    if d.get("grad_clip") == 0:
        d["grad_clip"] = None
    return TrainConfig.from_dict(d)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed/pinn/full"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=MODES, default="pinn")
    ap.add_argument("--resume", type=Path)
    add_config_args(ap)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = config_from_args(a, a.mode)
    summary = train(cfg, a.data, a.out, resume=a.resume)
    metrics = {"train": summary, "eval_best": evaluate_checkpoint(a.out / "best.pt", a.data, "cpu")}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
