"""Write the two-sentence (problem, method) summary of each human paper and AI idea.

    python summarize.py papers.jsonl ideas.jsonl.gz summaries.jsonl

papers.jsonl: one human paper per line, {"paper_id": seed id, "item": paper id, "title": ..., "abstract": ...}
ideas file:   data/main_sample/ideas_*.jsonl.gz (the idea is under "idea", the run number under "run")
"""
import gzip
import json
import sys

from llm import chat
from prompts import SUMMARY_SCHEMA, SUMMARY_SYSTEM, idea_text, paper_text

SUMMARIZER = "gemma4:31b"


def summarize(text):
    o, _ = chat(SUMMARIZER, SUMMARY_SYSTEM, text, SUMMARY_SCHEMA, think=False)
    return dict(problem=(o or {}).get("problem", ""), method=(o or {}).get("method", ""), desc_ok=o is not None)


def read(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main(papers, ideas, out):
    with open(out, "w", encoding="utf-8") as f:
        for r in read(papers):
            row = dict(model="human", paper_id=r["paper_id"], item=r["item"], **summarize(paper_text(r["title"], r["abstract"])))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for r in read(ideas):
            row = dict(model=r["model"], paper_id=r["paper_id"], item=r["run"], **summarize(idea_text(r["idea"])))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
