"""Run against the real GigaChat4 reference provider, with local weights."""

import json
import sys
import urllib.error
import urllib.request

MODEL = "gigachat4-37b-a4b-q8"
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18084/v1"


def chat(prompt, **extra):
    request = urllib.request.Request(
        URL + "/chat/completions",
        json.dumps(dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                        max_tokens=24, temperature=0, **extra)).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        if extra.get("stream"):
            chunks = [line[5:].strip() for line in response if line.startswith(b"data:")]
            if not chunks or chunks[-1] != b"[DONE]":
                raise RuntimeError("incomplete stream")
            return "".join(choice["delta"].get("content") or ""
                           for chunk in chunks[:-1]
                           for choice in json.loads(chunk)["choices"])
        result = json.load(response)
    if result["model"] != MODEL or result["choices"][0]["finish_reason"] != "stop":
        raise RuntimeError(result)
    usage = result["usage"]
    text = result["choices"][0]["message"]["content"]
    print(text, usage["prompt_tokens"], usage["completion_tokens"],
          round(usage["gufo"]["ttft_ms"]), round(usage["completion_tokens_per_second"], 2))
    return text


def check():
    with urllib.request.urlopen(URL + "/models", timeout=10) as response:
        if MODEL not in {row["id"] for row in json.load(response)["data"]}:
            raise RuntimeError("provider not visible")
    question = "Сколько будет 17+25? Ответь числом."
    answer = chat(question)
    if answer.strip() != "42":
        raise RuntimeError(answer)
    capital = chat("Назови столицу Франции одним словом.")
    if capital.strip().rstrip(".") != "Париж":
        raise RuntimeError(capital)
    if chat(question, stream=True) != answer:
        raise RuntimeError("stream or state reset mismatch")
    for args in [dict(tools=[dict(type="function", function=dict(
            name="clock", description="Time", parameters={"type": "object"}))]), {}]:
        try:
            chat("Который час?" if args else " слово" * 2100, **args)
        except urllib.error.HTTPError as error:
            print(error.code, error.read()[:180])
            if error.code not in (400, 413, 422):
                raise
        else:
            raise RuntimeError("unsupported request accepted")
    if chat(question) != answer:
        raise RuntimeError("state after rejection")


if __name__ == "__main__":
    check()
