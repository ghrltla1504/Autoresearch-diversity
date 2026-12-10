"""Assign a primary and a secondary paradigm to each summary, once per judge.

    python label.py summaries.jsonl(.gz) labels.jsonl

When a judge returns the same paradigm twice it is asked once more; if the two are still equal, ok is false
and the output is not used.
"""
import gzip
import json
import sys

from llm import chat
from prompts import LABEL_REMINDER, LABEL_SCHEMA, LABEL_SYSTEM, PARADIGM, label_prompt

JUDGES = {"qwen": "qwen3.5:122b", "gemma": "gemma4:31b"}


def ask(model, text):
    o, _ = chat(model, LABEL_SYSTEM, text, LABEL_SCHEMA, num_ctx=16384, num_predict=512, think=False)
    return (o or {}).get("primary"), (o or {}).get("secondary")


def label(judge, model, r):
    text = label_prompt(r["problem"], r["method"])
    p, s = ask(model, text)
    if p in PARADIGM and p == s:
        p, s = ask(model, text + LABEL_REMINDER)
    return dict(judge=judge, model=r["model"], paper_id=r["paper_id"], item=r["item"], primary=p, secondary=s,
                ok=p in PARADIGM and s in PARADIGM and p != s)


def main(summaries, out):
    with (gzip.open if summaries.endswith(".gz") else open)(summaries, "rt", encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["desc_ok"]]
    with open(out, "w", encoding="utf-8") as f:
        for judge, model in JUDGES.items():
            for r in rows:
                f.write(json.dumps(label(judge, model, r), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
