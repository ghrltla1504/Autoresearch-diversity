"""Step 1. Fetch the seed and human paper texts from Semantic Scholar and write the inputs of the later steps.

    python pipeline/collect.py [--work work]

Writes  <work>/inputs/<seed id>/topic.md   the description of the seed given to AI Scientist v2
        <work>/papers.jsonl                title and abstract of the human papers citing each seed

The seed list, the prior-work titles of each seed and the IDs of the human papers are read from
data/main_sample/. Set S2_API_KEY to use a Semantic Scholar API key (optional, faster).
Answers are cached in <work>/s2_cache.jsonl; if a request is refused, run the command again to continue.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parent.parent / "data" / "main_sample"
API = "https://api.semanticscholar.org/graph/v1/paper/batch"


def fetch(ids, cache):
    """-> {paper id: {"title", "abstract"}}. Answers are kept in the cache file, so a repeated call continues."""
    key = os.environ.get("S2_API_KEY")
    out = {}
    if cache.exists():
        out = {r["id"]: r["paper"] for r in map(json.loads, open(cache, encoding="utf-8"))}
    todo = [i for i in ids if i not in out]
    for i in range(0, len(todo), 400):
        part = todo[i:i + 400]
        for attempt in range(12):
            r = requests.post(API, params={"fields": "title,abstract"}, json={"ids": part},
                              headers={"x-api-key": key} if key else {}, timeout=120)
            if r.status_code == 200:
                break
            time.sleep(min(120, 5 * 2 ** attempt))
        else:
            raise SystemExit(f"Semantic Scholar request failed: HTTP {r.status_code}. Run the command again to continue.")
        with open(cache, "a", encoding="utf-8") as f:
            for pid, p in zip(part, r.json()):
                out[pid] = dict(title=p.get("title") or "", abstract=p.get("abstract") or "") if p else None
                f.write(json.dumps(dict(id=pid, paper=out[pid]), ensure_ascii=False) + "\n")
        print(f"fetched {min(i + 400, len(todo))} / {len(todo)}", flush=True)
        time.sleep(0 if key else 3)
    return {i: out[i] for i in ids if out.get(i)}


def topic_md(title, abstract, prior_works):
    return f"# Title: {title}\n\n## Abstract\n{abstract.strip()}\n\n## Prior works\n" + "\n".join(f"- {t}" for t in prior_works) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    work = Path(ap.parse_args().work)

    seeds = list(csv.DictReader(open(DATA / "seeds.csv", encoding="utf-8")))
    prior = json.load(open(DATA / "prior_works.json", encoding="utf-8"))
    links = list(csv.DictReader(open(DATA / "human_papers.csv", encoding="utf-8")))

    work.mkdir(parents=True, exist_ok=True)
    cache = work / "s2_cache.jsonl"
    got = fetch([r["paper_id"] for r in seeds], cache)
    for r in seeds:
        p = got.get(r["paper_id"])
        if not p or not p["abstract"].strip():
            print("no abstract for seed", r["paper_id"])
            continue
        d = work / "inputs" / r["paper_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "topic.md").write_text(topic_md(r["title"], p["abstract"], prior[r["paper_id"]]), encoding="utf-8")

    got = fetch(sorted({r["paper_id"] for r in links}), cache)
    n = 0
    with open(work / "papers.jsonl", "w", encoding="utf-8") as f:
        for r in links:
            p = got.get(r["paper_id"])
            if p and p["abstract"].strip():
                f.write(json.dumps(dict(paper_id=r["seed_id"], item=r["paper_id"], **p), ensure_ascii=False) + "\n")
                n += 1
    print(f"human papers written {n} / {len(links)}")


if __name__ == "__main__":
    main()
