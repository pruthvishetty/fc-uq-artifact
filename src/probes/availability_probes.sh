#!/bin/bash
# Availability probe suite — re-derives Table 1 of "Not For Sale" at any date.
# Requires: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY
# Each probe prints the provider's raw verdict; compare with the paper's table.
set -u
TOOLS='[{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]'

echo "## P1 OpenAI ChatCompletions: logprobs on tool call (expect logprobs.content=null)"
curl -s https://api.openai.com/v1/chat/completions -H "Authorization: Bearer $OPENAI_API_KEY" -H "content-type: application/json" \
  -d "{\"model\":\"gpt-4.1\",\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}],\"tools\":$TOOLS,\"logprobs\":true}" \
  | python3 -c "import json,sys; c=json.load(sys.stdin)['choices'][0]; print('tool_call:', bool(c['message'].get('tool_calls')), '| logprobs:', c.get('logprobs'))"

echo "## P2 OpenAI reasoning tier: logprobs param (expect rejection)"
curl -s https://api.openai.com/v1/chat/completions -H "Authorization: Bearer $OPENAI_API_KEY" -H "content-type: application/json" \
  -d '{"model":"gpt-5.5","messages":[{"role":"user","content":"hi"}],"logprobs":true}' \
  | python3 -c "import json,sys; print(json.load(sys.stdin).get('error',{}).get('message'))"

echo "## P3 OpenAI Responses API: function_call output item (expect no logprobs field)"
curl -s https://api.openai.com/v1/responses -H "Authorization: Bearer $OPENAI_API_KEY" -H "content-type: application/json" \
  -d '{"model":"gpt-4.1","input":"Weather in Paris?","tools":[{"type":"function","name":"get_weather","description":"d","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],"top_logprobs":5,"include":["message.output_text.logprobs"]}' \
  | python3 -c "import json,sys; [print(o['type'], '| has logprobs:', 'logprobs' in o) for o in json.load(sys.stdin).get('output',[])]"

echo "## P4 Anthropic: logprobs param (expect 'Extra inputs are not permitted')"
curl -s https://api.anthropic.com/v1/messages -H "x-api-key: $ANTHROPIC_API_KEY" -H "anthropic-version: 2023-06-01" -H "content-type: application/json" \
  -d '{"model":"claude-haiku-4-5-20251001","max_tokens":8,"logprobs":true,"messages":[{"role":"user","content":"hi"}]}' \
  | python3 -c "import json,sys; print(json.load(sys.stdin).get('error',{}).get('message'))"

echo "## P5 Gemini consumer API: responseLogprobs (expect 'not enabled')"
curl -s "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent" -H "x-goog-api-key: $GEMINI_API_KEY" -H "content-type: application/json" \
  -d '{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"responseLogprobs":true}}' \
  | python3 -c "import json,sys; r=json.load(sys.stdin); print(r.get('error',{}).get('message') or 'logprobsResult present: %s' % ('logprobsResult' in r.get('candidates',[{}])[0]))"

echo "## P6 OpenRouter: silent parameter handling (expect no-endpoints error with require_parameters)"
curl -s https://openrouter.ai/api/v1/chat/completions -H "Authorization: Bearer $OPENROUTER_API_KEY" -H "content-type: application/json" \
  -d '{"model":"qwen/qwen-2.5-72b-instruct","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"logprobs":true,"top_logprobs":5,"provider":{"require_parameters":true}}' \
  | python3 -c "import json,sys; r=json.load(sys.stdin); print(r.get('error',{}).get('message','logprobs returned OK')[:120])"

echo "## P7 sampling params: n on OpenRouter (expect 1 choice back = silently dropped)"
curl -s https://openrouter.ai/api/v1/chat/completions -H "Authorization: Bearer $OPENROUTER_API_KEY" -H "content-type: application/json" \
  -d '{"model":"meta-llama/llama-3.3-70b-instruct","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"n":4,"provider":{"order":["novita"],"allow_fallbacks":false}}' \
  | python3 -c "import json,sys; print('choices returned for n=4:', len(json.load(sys.stdin).get('choices',[])))"
