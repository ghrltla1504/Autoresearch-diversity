"""AI Scientist v2의 아이디어 생성 스크립트를 반복 실행한다.

계획 문서: 한 번 실행 = `--max-num-generations 1 --num-reflections 5`, 매번 topic 파일의 새 복사본으로.
(스크립트가 topic의 JSON에서 이전 아이디어를 다시 읽어 프롬프트에 넣기 때문에, 파일을 같이 쓰면 실행끼리 의존한다.)
스크립트 자체는 고치지 않는다. 실패한 실행은 다시 돌리지 않고 실패로 센다.

    python s02_run.py <모델> <입력: smoke 또는 1,2,3,4,5> <입력당 실행 수> <동시 실행 수>
    입력을 3:120,7:96 처럼 주면 input마다 전체 실행 수를 따로 준다 (이미 돈 실행은 건너뛴다).
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from config import AIS, INPUTS, RESULTS, RUNS, S2_KEY_FILE, inputs, model_dir

TIMEOUT = 1800      # 한 번 실행의 상한(초). 검색 재시도가 끝없이 이어질 때 끊는다.
# 시험용: 고친 AI Scientist 사본으로 돌릴 때만 쓴다. S2_AIS=사본 경로, S2_VARIANT=이름(결과 폴더와 파일 이름에 붙음).
AIS = os.environ.get("S2_AIS", str(AIS))
VAR = os.environ.get("S2_VARIANT", "")


def one(model, pid, k):
    d = RUNS / (model_dir(model) + ("__" + VAR if VAR else "")) / pid / f"run_{k:03d}"
    done = d / "done.json"
    if done.exists():
        return json.load(open(done))
    if d.exists():
        shutil.rmtree(d)                      # 중간에 끊긴 실행은 처음부터
    d.mkdir(parents=True)
    shutil.copy(INPUTS / pid / "topic.md", d / "topic.md")
    # OLLAMA_API_KEY: 스크립트가 빈 값을 넘기면 openai 라이브러리가 거부한다. Ollama는 이 값을 보지 않는다.
    env = dict(os.environ, S2_API_KEY=S2_KEY_FILE.read_text().strip(), OLLAMA_API_KEY="ollama", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "ai_scientist/perform_ideation_temp_free.py", "--model", model,
           "--max-num-generations", "1", "--num-reflections", "5", "--workshop-file", str(d / "topic.md")]
    t0 = time.time()
    with open(d / "run.log", "w") as log:
        try:
            rc = subprocess.run(cmd, cwd=AIS, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    sec = time.time() - t0
    text = (d / "run.log").read_text(errors="replace")
    try:
        ideas = json.load(open(d / "topic.json"))
    except Exception:
        ideas = []
    rec = dict(model=model_dir(model) + ("__" + VAR if VAR else ""), paper_id=pid, run=k, start=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
               seconds=round(sec, 1), returncode=rc, n_ideas=len(ideas),
               n_search_ok=len(re.findall(r"Response Status Code: 200", text)),
               n_search_429=len(re.findall(r"Response Status Code: 429", text)),
               backoff_seconds=round(sum(float(x) for x in re.findall(r"Backing off ([\d.]+) seconds", text)), 1),
               actions="|".join(a.strip()[:25] for a in re.findall(r"^Action: (.*)$", text, re.M)),
               parse_fail=int("Failed to parse LLM response" in text))
    json.dump(rec, open(done, "w"))
    return rec


def main():
    model, which, n, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    per = None
    if ":" in which:                                                 # "3:120,7:96": input마다 전체 실행 수를 따로 준다 (셋째 인자는 안 쓴다)
        per = {a.split(":")[0]: int(a.split(":")[1]) for a in which.split(",")}
        which = ",".join(per)
    ins = inputs(which)
    total = {r["paper_id"]: (per[r["order"]] if per else n) for r in ins}
    tasks = [(r["paper_id"], k) for k in range(max(total.values())) for r in ins if k < total[r["paper_id"]]]      # 입력들이 고르게 진행되도록 섞어서
    t0 = time.time()
    recs = []
    with ThreadPoolExecutor(workers) as ex:
        for i, rec in enumerate(ex.map(lambda t: one(model, *t), tasks)):
            recs.append(rec)
            print(f"{i + 1}/{len(tasks)} {rec['paper_id']} run {rec['run']} {rec['seconds']}s ideas {rec['n_ideas']} "
                  f"search {rec['n_search_ok']} 429 {rec['n_search_429']} backoff {rec['backoff_seconds']}s rc {rec['returncode']}", flush=True)
    # S2_TAG: 파일럿의 _main 파일을 덮어쓰지 않도록, 나중에 더 돌리는 실행은 꼬리표를 따로 준다 (예: ext).
    tag = f"{model_dir(model)}{'__' + VAR if VAR else ''}_{os.environ.get('S2_TAG') or ('smoke' if which == 'smoke' else 'main')}"
    with open(RESULTS / f"runs_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader(); w.writerows(recs)
    with open(RESULTS / f"ideas_{tag}.jsonl", "w", encoding="utf-8") as f:
        for rec in recs:
            p = RUNS / rec["model"] / rec["paper_id"] / f"run_{rec['run']:03d}" / "topic.json"
            for idea in (json.load(open(p)) if p.exists() else []):
                f.write(json.dumps(dict(model=rec["model"], paper_id=rec["paper_id"], run=rec["run"], idea=idea), ensure_ascii=False) + "\n")
    ok = sum(r["n_ideas"] > 0 for r in recs)
    print(f"끝: 실행 {len(recs)} 아이디어 나온 실행 {ok} 전체 {round((time.time() - t0) / 60, 1)}분 "
          f"실행당 평균 {round(sum(r['seconds'] for r in recs) / len(recs), 1)}초")


if __name__ == "__main__":
    main()
