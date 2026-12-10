"""One chat call to a local Ollama server with JSON-schema output at temperature 0."""
import json
import os
import time

import requests

HOST = os.environ.get("LLM_HOST", "http://127.0.0.1:11434")


def chat(model, system, user, schema, num_ctx=32768, num_predict=8192, seed=0, timeout=3600, tries=3, think=None):
    """-> (parsed JSON or None, meta). Retries with the next seed when the JSON is broken or cut off."""
    if think is False and model.startswith("gpt-oss"):
        think = "low"                       # gpt-oss cannot switch reasoning off
    meta = dict(model=model, done_reason="http_error", tries=0)
    for k in range(tries):
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "seed": seed + k, "num_ctx": num_ctx, "num_predict": num_predict},
        }
        if think is not None:
            body["think"] = think
        try:
            r = requests.post(HOST + "/api/chat", json=body, timeout=timeout)
        except requests.RequestException:
            r = None
        if r is None or r.status_code != 200:
            meta = dict(meta, done_reason="http_error", tries=k + 1)
            time.sleep(10)
            continue
        d = r.json()
        meta = dict(model=model, done_reason=d.get("done_reason"), tries=k + 1)
        try:
            obj = json.loads(d["message"]["content"])
            if d.get("done_reason") != "length":
                return obj, meta
        except Exception:
            pass
    return None, meta
