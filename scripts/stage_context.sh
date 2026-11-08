#!/bin/sh
# Copies what the images need from the three repositories into one folder for Cloud Build
# (gnn-fea-surrogate is 1.2 GB with its dataset; only the code and the 3 model files are needed).
#   scripts/stage_context.sh build/ctx
set -eu
OUT=${1:-build/ctx}
HERE=$(cd "$(dirname "$0")/.." && pwd)
GNN=$HERE/../gnn-fea-surrogate
BRK=$HERE/../bracket-fea
rm -rf "$OUT" && mkdir -p "$OUT/gnn-fea-surrogate/gnnsurrogate" "$OUT/gnn-fea-surrogate/scripts" \
    "$OUT/bracket-fea/bracketfea" "$OUT/bracket-fea/studies"
cp "$GNN"/gnnsurrogate/*.py "$OUT/gnn-fea-surrogate/gnnsurrogate/"
cp "$GNN"/scripts/screen_designs.py "$OUT/gnn-fea-surrogate/scripts/"
for s in 0 1 2; do
  mkdir -p "$OUT/gnn-fea-surrogate/results/runs/transformer_s$s"
  cp "$GNN/results/runs/transformer_s$s/model.pt" "$OUT/gnn-fea-surrogate/results/runs/transformer_s$s/"
done
cp "$BRK"/bracketfea/*.py "$OUT/bracket-fea/bracketfea/"
cp "$BRK"/studies/doe.py "$OUT/bracket-fea/studies/"
(cd "$HERE" && git ls-files -z | tar --null -T - -cf -) | (mkdir -p "$OUT/fea-surrogate-service" && cd "$OUT/fea-surrogate-service" && tar -xf -)
printf '%s\n' "$(cd "$HERE" && git rev-parse --short HEAD)" > "$OUT/fea-surrogate-service/GIT_SHA"
du -sh "$OUT"
