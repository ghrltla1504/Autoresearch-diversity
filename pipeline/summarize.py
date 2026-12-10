"""Step 3. Write the two-sentence (problem, method) summary of each human paper and AI idea.

    python pipeline/summarize.py [--work work]

Reads <work>/papers.jsonl and <work>/ideas_*.jsonl, writes <work>/summaries.jsonl.
Summaries already written are skipped, so an interrupted call can be repeated.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import chat
from prompts import SUMMARY_SCHEMA, SUMMARY_SYSTEM, idea_text, paper_text

SUMMARIZER = "gemma4:31b"


def summarize(text):
    o, m = chat(SUMMARIZER, SUMMARY_SYSTEM, text, SUMMARY_SCHEMA, think=False)
    return dict(problem=(o or {}).get("problem", ""), method=(o or {}).get("method", ""), desc_ok=o is not None, done_reason=m["done_reason"])


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if Path(path).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    work = Path(ap.parse_args().work)

    jobs = [(("human", r["paper_id"], r["item"]), paper_text(r["title"], r["abstract"])) for r in read(work / "papers.jsonl")]
    for f in sorted(work.glob("ideas_*.jsonl")):
        jobs += [((r["model"], r["paper_id"], r["run"]), idea_text(r["idea"])) for r in read(f)]
    out = work / "summaries.jsonl"
    done = {(r["model"], r["paper_id"], r["item"]) for r in read(out) if r["done_reason"] != "http_error"}
    todo = [j for j in jobs if j[0] not in done]
    print("summaries to write", len(todo), "of", len(jobs), flush=True)

    def one(job):
        (model, seed, item), text = job
        return dict(model=model, paper_id=seed, item=item, **summarize(text))

    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(4) as ex:
        for row in ex.map(one, todo):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
