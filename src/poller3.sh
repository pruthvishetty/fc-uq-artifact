#!/bin/bash
cd "$(dirname "$0")/.." && set -a && source .env && set +a
while true; do
  .venv/bin/python src/native_fc_batch.py collect1 2>&1 | grep -E "submitted|Traceback" | sed "s/^/[nfc1] /"
  .venv/bin/python src/native_fc_batch.py collect2 2>&1 | grep -E "merged|Traceback" | sed "s/^/[nfc2] /"
  done_n=$(python3 -c "
import json
s=json.load(open('results/batch_state.json'))
print(sum(1 for k in s if k.startswith('native-') and s[k].get('merged')))" 2>/dev/null || echo 0)
  [ "$done_n" = "2" ] && echo "[poller3] NATIVE ARMS DONE" && break
  sleep 240
done
