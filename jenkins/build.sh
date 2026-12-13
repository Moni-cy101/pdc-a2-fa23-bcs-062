#!/usr/bin/env bash
# Jenkins "Execute shell" build step - PDC A2, FA23-BCS-062
# Needs (from Jenkins Credentials, via "Use secret text(s) or file(s)"):
#   KAGGLE_API_TOKEN            secret text   (Kaggle API token)
#   DOCKER_USER / DOCKER_TOKEN  username + password (Docker Hub access token)
set -euo pipefail

KAGGLE_USERNAME="moni999"          # <- your Kaggle username
export KAGGLE_USERNAME
ROLL="fa23-bcs-062"
BATCH_DS="$KAGGLE_USERNAME/$ROLL-batches"
CKPT_DS="$KAGGLE_USERNAME/$ROLL-checkpoint"
KERNEL="$KAGGLE_USERNAME/pdc-a2-$ROLL-train"
IMAGE="$DOCKER_USER/$ROLL-food101"
APP_URL="${APP_URL:-http://localhost:8000}"
APP_PORT=8000
CONTAINER=food101
TAG="build-$BUILD_NUMBER"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "===== [1/4] Looking for a new batch file in the latest commit ====="
git log -1 --oneline
if ! git rev-parse -q --verify HEAD~1 >/dev/null; then
  echo "First commit - no previous commit to compare. Nothing to do."; exit 0
fi
BATCH_FILE="$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n 1 || true)"
if [ -z "$BATCH_FILE" ]; then
  echo "No batch file added or changed under data/ - stopping here."; exit 0
fi
BATCH_NAME="$(basename "$BATCH_FILE" .csv)"
echo "New batch: $BATCH_FILE  ($(($(wc -l < "$BATCH_FILE") - 1)) rows)"

mkdir -p "$WORK/batch"
cp "$BATCH_FILE" "$WORK/batch/"
cat > "$WORK/batch/dataset-metadata.json" <<JSON
{"title": "$ROLL-batches", "id": "$BATCH_DS", "licenses": [{"name": "CC0-1.0"}]}
JSON
kaggle datasets version -p "$WORK/batch" -m "$BATCH_NAME ($TAG)"

echo "Waiting for Kaggle dataset $BATCH_DS to be ready..."
for i in $(seq 1 60); do
  ST="$(kaggle datasets status "$BATCH_DS" 2>&1 | tail -n 1)"
  echo "  dataset status: $ST"
  [ "$ST" = "ready" ] && break
  case "$ST" in *rror*) echo "Dataset upload failed"; exit 1;; esac
  [ "$i" = 60 ] && { echo "Dataset not ready after 10 min"; exit 1; }
  sleep 10
done

echo "===== [2/4] Starting retraining on Kaggle (GPU T4 x2) ====="
mkdir -p "$WORK/kernel"
cp kaggle/kernel-metadata.json "$WORK/kernel/"
sed "s/^RUN_TAG = \"manual\"/RUN_TAG = \"$TAG\"/" kaggle/train.py > "$WORK/kernel/train.py"
grep -n '^RUN_TAG' "$WORK/kernel/train.py"
kaggle kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4

echo "===== [3/4] Waiting for the Kaggle run (timeout 40 min) ====="
START=$(date +%s)
sleep 60
while true; do
  ELAPSED=$(( $(date +%s) - START ))
  if [ "$ELAPSED" -gt 2400 ]; then echo "Kaggle run timed out after 40 min"; exit 1; fi
  RAW="$(kaggle kernels status "$KERNEL" 2>&1 || true)"
  ST="$(echo "$RAW" | grep -o 'has status "[^"]*"' | tr '[:upper:]' '[:lower:]' || true)"
  echo "  [$((ELAPSED / 60)) min] ${ST:-$RAW}"
  case "$ST" in
    *error*|*cancel*)
      echo "Kaggle run failed - log:"; kaggle kernels output "$KERNEL" -p "$WORK/out" -o --file-pattern '.*\.log' || true
      cat "$WORK"/out/*.log 2>/dev/null | tail -n 60 || true
      exit 1 ;;
    *complete*)
      # make sure this is OUR run, not the previous version's output
      rm -rf "$WORK/out"; mkdir -p "$WORK/out"
      kaggle kernels output "$KERNEL" -p "$WORK/out" -o -q --file-pattern 'metrics\.json'
      GOT="$(python3 -c "import json;print(json.load(open('$WORK/out/metrics.json')).get('run_tag'))" 2>/dev/null || echo none)"
      if [ "$GOT" = "$TAG" ]; then break; fi
      echo "  (output is from an older run: $GOT - still waiting)" ;;
  esac
  sleep 30
done

echo "===== [4/4] Downloading model.pt and metrics.json ====="
kaggle kernels output "$KERNEL" -p "$WORK/out" -o --file-pattern '^(model\.pt|metrics\.json)$'
ls -lh "$WORK/out"
cat "$WORK/out/metrics.json"

echo "===== Gate: compare with the running app ====="
NEW_ACC="$(python3 -c "import json;print(json.load(open('$WORK/out/metrics.json'))['accuracy'])")"
CUR_ACC="$(curl -s -m 10 "$APP_URL/accuracy" | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)"
echo "new model accuracy:     $NEW_ACC"
echo "running app accuracy:   $CUR_ACC"

if python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$CUR_ACC') else 1)"; then
  # stamp the version of the model we are about to deploy
  python3 - "$WORK/out/metrics.json" "$TAG" <<'PY'
import json, sys
p, tag = sys.argv[1], sys.argv[2]
m = json.load(open(p)); m["model_version"] = tag
json.dump(m, open(p, "w"), indent=2)
PY

  echo "Uploading model.pt as a new version of $CKPT_DS"
  mkdir -p "$WORK/ckpt"
  cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
  cat > "$WORK/ckpt/dataset-metadata.json" <<JSON
{"title": "$ROLL-checkpoint", "id": "$CKPT_DS", "licenses": [{"name": "CC0-1.0"}]}
JSON
  kaggle datasets version -p "$WORK/ckpt" -m "$TAG acc=$NEW_ACC batch=$BATCH_NAME"

  echo "Building and pushing Docker image"
  cp "$WORK/out/model.pt" "$WORK/out/metrics.json" app/
  docker build -t "$IMAGE:latest" -t "$IMAGE:$TAG" .
  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker push "$IMAGE:latest"
  docker push "$IMAGE:$TAG"

  echo "Replacing the running container"
  docker rm -f "$CONTAINER" 2>/dev/null || true
  docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:latest"
  for i in $(seq 1 30); do
    curl -s -m 5 "$APP_URL/accuracy" && break
    sleep 3
  done
  echo
  echo "model deployed"
else
  echo "model rejected"
fi
