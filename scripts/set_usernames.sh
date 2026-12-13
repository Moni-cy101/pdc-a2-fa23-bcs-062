#!/usr/bin/env bash
# Puts your Kaggle username into kernel-metadata.json and jenkins/build.sh.
# Run once from the repo root:  bash scripts/set_usernames.sh <kaggle-username>
set -euo pipefail
U="${1:?kaggle username}"
sed -i "s/KAGGLE_USERNAME\//$U\//g" kaggle/kernel-metadata.json
sed -i "s/^KAGGLE_USERNAME=\"KAGGLE_USERNAME\"/KAGGLE_USERNAME=\"$U\"/" jenkins/build.sh
grep -n "$U" kaggle/kernel-metadata.json jenkins/build.sh
