#!/usr/bin/env bash
# Strong scaling of stage 1 (Spark ETL): the same POINT2025 files parsed with 1, 2, 4, 8 … local cores.
# Run inside the container:
#   docker compose exec dev bash scripts/spark_scaling.sh [temps…]      # default: 293.6K 600K
# Writes one JSON line per core count to data/processed/scaling/etl_scaling.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."
CORES="${CORES:-1 2 4 8}"
[ "$#" -gt 0 ] || set -- 293.6K 600K
DIRS=(); for T in "$@"; do DIRS+=("data/raw/point2025/${T%K}K"); done
OUT=data/processed/scaling
mkdir -p "$OUT"
: > "$OUT/etl_scaling.jsonl"
for n in $CORES; do
  echo ">> ETL with local[$n] on ${DIRS[*]}"
  SPARK_MASTER="local[$n]" python -m heisenbig.etl --raw-dir "${DIRS[@]}" --out "$OUT/xs_long_$n" 2>/dev/null \
    | tail -1 | python -c "import json,sys; d=json.loads(sys.stdin.read()); d['cores']=$n; d['temps']='$*'; print(json.dumps(d))" \
    >> "$OUT/etl_scaling.jsonl"
  tail -1 "$OUT/etl_scaling.jsonl"
  rm -rf "$OUT/xs_long_$n"
done
