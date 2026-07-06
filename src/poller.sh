#!/bin/bash
# Poll batch pipeline every 4 min; run collect passes; log milestones.
cd "$(dirname "$0")/.." && set -a && source .env && set +a
while true; do
  .venv/bin/python src/batch_runner.py collect1 2>&1 | grep -E "stage2 submitted|Error|Traceback" | sed "s/^/[collect1] /"
  .venv/bin/python src/batch_runner.py collect2 2>&1 | grep -E "merged|Error|Traceback" | sed "s/^/[collect2] /"
  merged=$(python3 -c "import json;s=json.load(open('results/batch_state.json'));print(sum(1 for v in s.values() if v.get('merged')))" 2>/dev/null || echo 0)
  echo "[poller] merged arms: $merged/4 at $(date +%H:%M)"
  [ "$merged" = "4" ] && echo "[poller] ALL BATCH ARMS MERGED" && break
  sleep 240
done
