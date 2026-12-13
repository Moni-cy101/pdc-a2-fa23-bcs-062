#!/usr/bin/env bash
# After the FIRST Kaggle run has finished: download the model, save it as the
# first checkpoint, build + push the Docker image (latest and build-0), run it.
# Needs KAGGLE_API_TOKEN exported and `docker login` done.
# Run from the repo root:  bash scripts/deploy_first_model.sh <kaggle-username> <dockerhub-username>
set -euo pipefail
U="${1:?kaggle username}"; D="${2:?dockerhub username}"
ROLL=fa23-bcs-062
IMAGE="$D/$ROLL-food101"
T="$(mktemp -d)"

kaggle kernels status "$U/pdc-a2-$ROLL-train"
kaggle kernels output "$U/pdc-a2-$ROLL-train" -p "$T" -o --file-pattern '^(model\.pt|metrics\.json)$'
cat "$T/metrics.json"

mkdir -p "$T/ckpt"; cp "$T/model.pt" "$T/metrics.json" "$T/ckpt/"
cat > "$T/ckpt/dataset-metadata.json" <<JSON
{"title": "$ROLL-checkpoint", "id": "$U/$ROLL-checkpoint", "licenses": [{"name": "CC0-1.0"}]}
JSON
kaggle datasets version -p "$T/ckpt" -m "first model (build-0)"

cp "$T/model.pt" "$T/metrics.json" app/
docker build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
docker push "$IMAGE:latest"
docker push "$IMAGE:build-0"
docker rm -f food101 2>/dev/null || true
docker run -d --name food101 --restart always -p 8000:8000 "$IMAGE:latest"
sleep 20
curl -s http://localhost:8000/accuracy; echo
