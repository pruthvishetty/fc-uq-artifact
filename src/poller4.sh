#!/bin/bash
cd "$(dirname "$0")/.." && set -a && source .env && set +a
while true; do
  .venv/bin/python src/native55_responses.py collect1 2>&1 | grep -E "submitted|Traceback" | sed "s/^/[n55r1] /"
  .venv/bin/python src/native55_responses.py collect2 2>&1 | grep -E "merged|Traceback" | sed "s/^/[n55r2] /"
  m=$(python3 -c "import json;print(1 if json.load(open('results/batch_state.json')).get('native55r',{}).get('merged') else 0)" 2>/dev/null || echo 0)
  [ "$m" = "1" ] && echo "[poller4] NATIVE 5.5 DONE" && break
  sleep 240
done
