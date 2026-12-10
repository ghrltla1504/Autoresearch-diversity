"""Step 2b. Generate ideas with the idea-generation stage of AI Scientist v2, one idea per run.

    python pipeline/generate.py --ai-scientist AI-Scientist-v2 --model ollama/gpt-oss:120b --runs 50 [--work work]
    python pipeline/generate.py --ai-scientist AI-Scientist-v2 --model ollama/qwen3.5:122b --runs 27 [--work work]

Every run starts from a fresh copy of the seed's topic.md (five reflection rounds, time limit 1,800 seconds).
A failed run is not repeated. Seeds with fewer than 20 ideas get 10 more runs at a time, up to 100 runs.
Finished runs are skipped, so an interrupted call can be repeated. Writes <work>/ideas_<model>.jsonl.

The Ollama server must serve the model with a context length of 65,536 tokens (OLLAMA_CONTEXT_LENGTH=65536).
Set OLLAMA_BASE_URL if the server is not at http://localhost:11434/v1, and S2_API_KEY for the literature search.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "main_sample"
TIMEOUT = 1800                    # seconds per run
TARGET, STEP, MAX_RUNS = 20, 10, 100


def model_name(model):
    """ollama/gpt-oss:120b -> gpt-oss-120b__fix1 (the name used in the data files)"""
    return model.replace("ollama/", "").replace(":", "-").replace("/", "-") + "__fix1"


def one(ais, work, model, seed, k):
    """Run number k for one seed -> number of ideas it produced."""
    d = work / "runs" / model_name(model) / seed / f"run_{k:03d}"
    done = d / "done.json"
    if done.exists():
        return json.load(open(done))["n_ideas"]
    if d.exists():
        shutil.rmtree(d)          # an interrupted run starts over
    d.mkdir(parents=True)
    shutil.copy(work / "inputs" / seed / "topic.md", d / "topic.md")
    env = dict(os.environ, OLLAMA_API_KEY="ollama", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "ai_scientist/perform_ideation_temp_free.py", "--model", model,
           "--max-num-generations", "1", "--num-reflections", "5", "--workshop-file", str((d / "topic.md").resolve())]
    with open(d / "run.log", "w") as log:
        try:
            rc = subprocess.run(cmd, cwd=ais, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    try:
        n = len(json.load(open(d / "topic.json")))
    except Exception:
        n = 0
    json.dump(dict(returncode=rc, n_ideas=n), open(done, "w"))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai-scientist", required=True, help="patched checkout of AI Scientist v2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, required=True, help="runs per seed before the extra runs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--work", default="work")
    a = ap.parse_args()
    ais, work = Path(a.ai_scientist).resolve(), Path(a.work)

    seeds = [r["paper_id"] for r in sorted(csv.DictReader(open(DATA / "seeds.csv", encoding="utf-8")), key=lambda r: int(r["order"]))]
    seeds = [s for s in seeds if (work / "inputs" / s / "topic.md").exists()]
    runs, ideas = {s: 0 for s in seeds}, {s: 0 for s in seeds}
    want = {s: a.runs for s in seeds}
    while True:
        tasks = [(s, k) for k in range(max(want.values())) for s in seeds if runs[s] <= k < want[s]]
        if not tasks:
            break
        with ThreadPoolExecutor(a.workers) as ex:
            for (s, k), n in zip(tasks, ex.map(lambda t: one(ais, work, a.model, *t), tasks)):
                runs[s] += 1
                ideas[s] += n
        print(f"runs {sum(runs.values())}, ideas {sum(ideas.values())}, seeds with {TARGET} ideas {sum(v >= TARGET for v in ideas.values())} / {len(seeds)}", flush=True)
        want = {s: min(runs[s] + STEP, MAX_RUNS) if ideas[s] < TARGET else runs[s] for s in seeds}

    name = model_name(a.model)
    with open(work / f"ideas_{name}.jsonl", "w", encoding="utf-8") as f:
        for s in seeds:
            for k in range(runs[s]):
                p = work / "runs" / name / s / f"run_{k:03d}" / "topic.json"
                for idea in (json.load(open(p)) if p.exists() else []):
                    f.write(json.dumps(dict(model=name, paper_id=s, run=k, idea=idea), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
