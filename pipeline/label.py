"""Step 4. Assign a primary and a secondary paradigm to each summary, once per judge.

    python pipeline/label.py [--work work]

Reads <work>/summaries.jsonl, writes <work>/labels.jsonl. When a judge returns the same paradigm twice it is
asked once more; if the two are still equal, ok is false and the output is not used.
Labels already written are skipped, so an interrupted call can be repeated.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import chat
from prompts import LABEL_REMINDER, LABEL_SCHEMA, LABEL_SYSTEM, PARADIGM, label_prompt

JUDGES = {"qwen": "qwen3.5:122b", "gemma": "gemma4:31b"}


def ask(model, text):
    o, m = chat(model, LABEL_SYSTEM, text, LABEL_SCHEMA, num_ctx=16384, num_predict=512, think=False)
    return (o or {}).get("primary"), (o or {}).get("secondary"), m["done_reason"]


def label(judge, model, r):
    text = label_prompt(r["problem"], r["method"])
    p, s, reason = ask(model, text)
    if p in PARADIGM and p == s:
        p, s, reason = ask(model, text + LABEL_REMINDER)
    return dict(judge=judge, model=r["model"], paper_id=r["paper_id"], item=r["item"], primary=p, secondary=s,
                ok=p in PARADIGM and s in PARADIGM and p != s, done_reason=reason)


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if Path(path).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    work = Path(ap.parse_args().work)

    last = {(r["model"], r["paper_id"], r["item"]): r for r in read(work / "summaries.jsonl")}
    rows = [r for r in last.values() if r["desc_ok"]]
    out = work / "labels.jsonl"
    done = {(r["judge"], r["model"], r["paper_id"], r["item"]) for r in read(out) if r["done_reason"] != "http_error"}
    with open(out, "a", encoding="utf-8") as f:
        for judge, model in JUDGES.items():           # one judge at a time: the server keeps one model loaded
            todo = [r for r in rows if (judge, r["model"], r["paper_id"], r["item"]) not in done]
            print(judge, "labels to write", len(todo), "of", len(rows), flush=True)
            with ThreadPoolExecutor(4) as ex:
                for row in ex.map(lambda r, j=judge, m=model: label(j, m, r), todo):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
