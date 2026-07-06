#!/bin/bash
# Poll variants + effort batches every 5 min until all collected/merged.
cd "$(dirname "$0")/.." && set -a && source .env && set +a
while true; do
  .venv/bin/python src/variants_batch.py collect 2>&1 | grep -E "collected|Error|Traceback" | sed "s/^/[variants] /"
  .venv/bin/python src/effort_batch.py collect1 2>&1 | grep -E "submitted|Error|Traceback" | sed "s/^/[effort1] /"
  .venv/bin/python src/effort_batch.py collect2 2>&1 | grep -E "merged|Error|Traceback" | sed "s/^/[effort2] /"
  done_n=$(python3 -c "
import json
s=json.load(open('results/batch_state.json'))
v=sum(1 for k in s if k.startswith('variants_') and s[k].get('done'))
e=sum(1 for k in s if k.startswith('effort_') and s[k].get('merged'))
print(v+e)" 2>/dev/null || echo 0)
  [ "$done_n" = "5" ] && echo "[poller2] ALL VARIANT+EFFORT BATCHES DONE" && break
  sleep 300
done
