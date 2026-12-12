#!/usr/bin/env bash
# Download NNDC ENDF/B-VIII.1 POINT2025 (resonances reconstructed + Doppler-broadened,
# linear-linear pointwise MF=1-3) for one or more temperatures, and extract to
# data/raw/point2025/<T>/ZAzzzaaa[.mN]  (558 materials per temperature).
#
# Usage (host or container):
#   bash scripts/download_point2025.sh                 # 293.6K only (~243 MB download)
#   bash scripts/download_point2025.sh 293.6K 600K 900K
#   bash scripts/download_point2025.sh 0K 600K 900K 1200K   # scale-up set (~1.4 GB download, ~4 GB extracted)
#
# Available: 0K 293.6K 600K 900K 1200K 1500K 1800K (+ astrophysical temperatures).
# https://www.nndc.bnl.gov/endf-library/B-VIII.1/POINT2025
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
DL_DIR="$DATA_DIR/downloads/point2025"
OUT_DIR="$DATA_DIR/raw/point2025"
BASE_URL="https://www.nndc.bnl.gov/endf-library/B-VIII.1/POINT2025/files"

# NNDC publishes no checksum file for POINT2025; these were recorded on first download.
# Temperatures without an entry are checked with `gzip -t` only.
known_md5() {
  case "$1" in
    0K)     echo "cb458904aaacf513f06c55c7ab73c5c6" ;;
    293.6K) echo "12c5839b18a9b8ac21ebc138112af797" ;;
    600K)   echo "d6bfda84c8e0949da262c518addbbefa" ;;
    900K)   echo "409a710b1b171ea05e616d0930c3aee0" ;;
    1200K)  echo "956570cb179af44c9e255b0d2689860d" ;;
    *) echo "" ;;
  esac
}

md5_of() {
  if command -v md5sum >/dev/null; then md5sum "$1" | awk '{print $1}'; else md5 -q "$1"; fi
}

[ "$#" -gt 0 ] || set -- 293.6K
mkdir -p "$DL_DIR" "$OUT_DIR"

for T in "$@"; do
  T="${T%K}K"                                   # accept "600" or "600K"
  TARBALL="$DL_DIR/$T.tar.gz"
  if [ ! -f "$TARBALL" ]; then
    echo ">> Downloading $BASE_URL/$T.tar.gz"
    curl -fL --retry 3 -o "$TARBALL.part" "$BASE_URL/$T.tar.gz"
    mv "$TARBALL.part" "$TARBALL"
  fi

  expected="$(known_md5 "$T")"
  if [ -n "$expected" ]; then
    echo ">> Verifying MD5 ($T)"
    actual="$(md5_of "$TARBALL")"
    [ "$actual" = "$expected" ] || { echo "MD5 mismatch for $T: $actual != $expected"; exit 1; }
  else
    echo ">> No recorded MD5 for $T; checking gzip integrity (record: $(md5_of "$TARBALL"))"
    gzip -t "$TARBALL"
  fi

  echo ">> Extracting $T to $OUT_DIR/$T"
  tar -xzf "$TARBALL" -C "$OUT_DIR"            # archive top-level directory is "<T>/"
  echo ">> Done: $(find "$OUT_DIR/$T" -type f -name 'ZA*' | wc -l | tr -d ' ') files in $OUT_DIR/$T"
done
