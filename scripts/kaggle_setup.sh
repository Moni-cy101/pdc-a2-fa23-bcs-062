#!/usr/bin/env bash
# One-time Kaggle setup: creates the two private datasets and starts the
# FIRST training run (Part-I). Needs:  export KAGGLE_API_TOKEN=...  first.
# Run from the repo root:  bash scripts/kaggle_setup.sh <kaggle-username>
set -euo pipefail
U="${1:?usage: bash scripts/kaggle_setup.sh <kaggle-username>}"
ROLL=fa23-bcs-062
T="$(mktemp -d)"

for NAME in batches checkpoint; do
  mkdir -p "$T/$NAME"
  echo "Placeholder - real files are uploaded by Jenkins." > "$T/$NAME/README.txt"
  cat > "$T/$NAME/dataset-metadata.json" <<JSON
{"title": "$ROLL-$NAME", "id": "$U/$ROLL-$NAME", "licenses": [{"name": "CC0-1.0"}]}
JSON
  kaggle datasets create -p "$T/$NAME" || echo "($ROLL-$NAME may already exist)"
done

for NAME in batches checkpoint; do
  until [ "$(kaggle datasets status "$U/$ROLL-$NAME" | tail -n 1)" = "ready" ]; do sleep 10; done
  echo "$U/$ROLL-$NAME ready"
done

echo "Starting the first training run (GPU T4 x2) ..."
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
echo "Watch it at https://www.kaggle.com/code/$U/pdc-a2-$ROLL-train"
echo "Check status with:  kaggle kernels status $U/pdc-a2-$ROLL-train"
