#!/usr/bin/env bash
# Fusion heat-transport PINN: the whole workflow (data -> training -> Spark evaluation -> figures).
#
#   bash scripts/run_pinn.sh smoke   # ~5 min: tiny versions of every step, outputs in data/processed/pinn/smoke/
#   bash scripts/run_pinn.sh full    # the measured experiments in docs/fusion_pinn_report.md (~2.5 h on 10 cores)
#
# Runs inside the dev container (docker compose up -d first), or directly if already inside it.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-smoke}"

py() {
  if [ -f /.dockerenv ]; then python -m "$@"; else docker compose exec -T dev python -m "$@"; fi
}

if [ "$MODE" = "smoke" ]; then
  R=data/processed/pinn/smoke
  py heisenbig.pinn.generate --quick --out $R/data
  py heisenbig.pinn.experiment --data $R/data --out $R/runs --epochs 40 --eval-every 10
  py heisenbig.pinn.bench suite --ckpt $R/runs/pinn/best.pt --out $R/bench \
      --sizes 10000 100000 --residual-sizes 10000 --scaling-size 100000 --scaling-cores 1 2 \
      --repeats 1 --fresh
  py heisenbig.pinn.ablation train --data $R/data --out $R/ablation --seeds 0 1 --epochs 20 \
      --jobs 3 --threads 1 -- --eval-every 5
  py heisenbig.pinn.report spark-eval --ablation $R/ablation --data $R/data \
      --points $R/bench/points/n100000 --residual-points $R/bench/points/n10000
  py heisenbig.pinn.report figures --ablation $R/ablation --bench $R/bench --field-data $R/data --out $R/figures
  echo "smoke run complete: $R"
elif [ "$MODE" = "full" ]; then
  P=data/processed/pinn
  # 1. datasets (Spark): whole-domain labels, and labels only for t <= 0.5
  py heisenbig.pinn.generate
  py heisenbig.pinn.generate --data-t-max 0.5 --out $P/extrap_t05
  # 2. Phase 2: baseline vs PINN, 3000 epochs
  py heisenbig.pinn.experiment --data $P/full --out $P/runs/main --epochs 3000 --eval-every 25 --threads 5
  py heisenbig.pinn.experiment --data $P/extrap_t05 --out $P/runs/extrap_t05 --epochs 3000 --eval-every 25 --threads 5
  # 3. Phase 3: scalability benchmark (serial vs Spark), each configuration in a fresh process
  py heisenbig.pinn.bench suite --ckpt $P/runs/main/pinn/best.pt --out $P/bench \
      --sizes 10000 100000 1000000 10000000 --residual-sizes 10000 100000 1000000 10000000 \
      --scaling-size 1000000 --scaling-cores 1 2 4 8 10 --scaling-residual --repeats 2 --fresh
  # 4. ablation: data-only / PINN lambda_pde=0.1 / PINN lambda_pde=1, seeds 0-2, 2000 epochs
  for D in full extrap_t05; do
    N=$([ "$D" = full ] && echo main || echo extrap_t05)
    py heisenbig.pinn.ablation train --data $P/$D --out $P/ablation/$N --epochs 2000 --jobs 5 --threads 1 \
        -- --eval-every 25 --max-minutes 40
    py heisenbig.pinn.ablation train --data $P/$D --out $P/ablation/$N --epochs 2000 --jobs 5 --threads 1 \
        --resume-stopped -- --eval-every 25
    py heisenbig.pinn.report spark-eval --ablation $P/ablation/$N --data $P/$D \
        --points $P/bench/points/n1000000 --residual-points $P/bench/points/n100000
  done
  # 5. figures
  py heisenbig.pinn.report figures --ablation $P/ablation/main $P/ablation/extrap_t05 \
      --bench $P/bench --field-data $P/full --out $P/figures
else
  echo "usage: $0 [smoke|full]" >&2
  exit 2
fi
