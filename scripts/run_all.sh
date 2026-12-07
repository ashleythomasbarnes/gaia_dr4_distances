#!/usr/bin/env bash
# Run the pipeline for every cloud (3 in parallel), one log per cloud in results/.
# Usage: scripts/run_all.sh [extra run_cloud.py args, e.g. --refresh]
cd "$(dirname "$0")/.."
CLOUDS=${CLOUDS:-"A B C D E F G H I J"}
echo $CLOUDS | tr ' ' '\n' | xargs -P 3 -I{} sh -c \
  "conda run -n astro python scripts/run_cloud.py --cloud {} --ukidss $* > results/cloud{}_run.log 2>&1; echo cloud {} exit \$?"
conda run -n astro python scripts/summary_plot.py
