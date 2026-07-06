"""Pilot: validate the harness end-to-end on a small BFCL slice."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from harness import ChatClient, run

client = ChatClient(
    base_url="https://api.openai.com/v1",
    api_key=os.environ["OPENAI_API_KEY"],
    model=os.environ.get("PILOT_MODEL", "gpt-4.1-mini"),
    supports_logprobs=True,
)

run(
    client,
    categories=["simple_python", "multiple", "live_simple"],
    limit_per_cat=25,
    out_path=os.path.join(os.path.dirname(__file__), "..", "results",
                          f"pilot_{client.model.replace('/', '_')}.jsonl"),
    k_samples=4,
)
print("pilot complete")
