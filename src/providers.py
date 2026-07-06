"""Anthropic and Gemini adapters normalized to the OpenAI chat-completions
response shape the harness consumes:
  {"choices": [{"message": {"content": str}, "logprobs": None}],
   "usage": {"prompt_tokens": int, "completion_tokens": int},
   "model": snapshot}
Neither provider exposes logprobs (that's a finding, not a limitation of this
code); supports_logprobs is False on both.
"""

import time

import requests


def _split_system(messages):
    system = ""
    rest = []
    for m in messages:
        if m["role"] == "system":
            system = (system + "\n\n" + m["content"]).strip() if system else m["content"]
        else:
            rest.append(m)
    return system, rest


class AnthropicClient:
    supports_logprobs = False
    supports_temperature = True

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    def chat(self, messages, temperature=0.0, n=1, logprobs=False, top_logprobs=10,
             max_tokens=1024, retries=4):
        system, msgs = _split_system(messages)
        body = {"model": self.model, "max_tokens": max_tokens,
                "temperature": min(temperature, 1.0), "messages": msgs}
        if system:
            body["system"] = system
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        choices, tin, tout, snap = [], 0, 0, self.model
        for _ in range(n):  # Anthropic has no n param; direct mode is smoke-test scale
            last_err = None
            for attempt in range(retries):
                try:
                    r = requests.post("https://api.anthropic.com/v1/messages",
                                      json=body, headers=headers, timeout=180)
                    if r.status_code == 200:
                        j = r.json()
                        text = "".join(b.get("text", "") for b in j["content"]
                                       if b["type"] == "text")
                        choices.append({"message": {"content": text}, "logprobs": None})
                        tin += j["usage"]["input_tokens"]
                        tout += j["usage"]["output_tokens"]
                        snap = j.get("model", self.model)
                        break
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    if r.status_code in (400, 401, 403, 404):
                        break
                except requests.RequestException as e:
                    last_err = str(e)
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"anthropic chat failed: {last_err}")
            if last_err and not choices:
                raise RuntimeError(f"anthropic chat failed: {last_err}")
        return {"choices": choices, "model": snap,
                "usage": {"prompt_tokens": tin, "completion_tokens": tout}}


class GeminiClient:
    supports_logprobs = False
    supports_temperature = True

    def __init__(self, api_key: str, model: str, thinking_budget: int = 0):
        self.api_key = api_key
        self.model = model
        self.thinking_budget = thinking_budget

    def chat(self, messages, temperature=0.0, n=1, logprobs=False, top_logprobs=10,
             max_tokens=1024, retries=4):
        system, msgs = _split_system(messages)
        contents = [{"role": "model" if m["role"] == "assistant" else "user",
                     "parts": [{"text": m["content"]}]} for m in msgs]
        gen_cfg = {"temperature": temperature, "candidateCount": n,
                   "maxOutputTokens": max_tokens + self.thinking_budget + 256,
                   "thinkingConfig": {"thinkingBudget": self.thinking_budget}}
        body = {"contents": contents, "generationConfig": gen_cfg}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent")
        last_err = None
        for attempt in range(retries):
            try:
                r = requests.post(url, json=body, timeout=180,
                                  headers={"x-goog-api-key": self.api_key,
                                           "content-type": "application/json"})
                if r.status_code == 200:
                    j = r.json()
                    cands = j.get("candidates", [])
                    if not cands:
                        last_err = f"no candidates: {str(j)[:200]}"
                    else:
                        choices = []
                        for c in cands:
                            parts = c.get("content", {}).get("parts", [])
                            text = "".join(p.get("text", "") for p in parts)
                            choices.append({"message": {"content": text},
                                            "logprobs": None})
                        u = j.get("usageMetadata", {})
                        return {"choices": choices,
                                "model": j.get("modelVersion", self.model),
                                "usage": {"prompt_tokens": u.get("promptTokenCount", 0),
                                          "completion_tokens":
                                              u.get("candidatesTokenCount", 0)
                                              + u.get("thoughtsTokenCount", 0)}}
                else:
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    if r.status_code in (400, 401, 403, 404):
                        break
            except requests.RequestException as e:
                last_err = str(e)
            time.sleep(2 ** attempt)
        raise RuntimeError(f"gemini chat failed for {self.model}: {last_err}")
