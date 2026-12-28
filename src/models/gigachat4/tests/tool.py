"""Round-trip one GCML call through the actual OpenAI-compatible server."""

import json
import sys
import urllib.request

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18084/v1"
messages = [{"role": "user", "content": "Узнай код города Омск через lookup. Ответь только кодом."}]
tool = {"type": "function", "function": {
    "name": "lookup", "description": "Получить код города",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False}}}


def generate(choice):
    request = urllib.request.Request(
        url + "/chat/completions",
        json.dumps(dict(model="gigachat4-37b-a4b-q8", messages=messages,
                        temperature=0, tools=[tool], tool_choice=choice,
                        parallel_tool_calls=False, max_tokens=96)).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        print(error.read()[:512])
        raise
    print(result["choices"], flush=True)
    return result["choices"][0]


first = generate("required")
if first["finish_reason"] != "tool_calls":
    raise RuntimeError("expected a function call")
assistant = first["message"]
call, = assistant["tool_calls"]
if call["function"]["name"] != "lookup" or json.loads(
        call["function"]["arguments"]) != {"city": "Омск"}:
    raise RuntimeError("incorrect tool arguments")
messages.append(assistant)
messages.append({"role": "tool", "tool_call_id": call["id"], "content": "73192"})
second = generate("none")
if second["finish_reason"] != "stop" or "73192" not in second["message"]["content"]:
    raise RuntimeError("tool result missing")
