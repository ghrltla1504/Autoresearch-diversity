"""Study 2 공통 경로. 데이터 원본은 pod에만, 요약은 codes/results 아래에 둔다."""
import os
from pathlib import Path

DATA = Path("/home/irteam/data-vol1/autoresearch-diversity/study2")
RESULTS = Path("/home/irteam/codes/results/autoresearch-diversity/study2")

AIS = DATA / "AI-Scientist-v2"                 # github.com/SakanaAI/AI-Scientist-v2 (commit 96bd516, 2025-12-19)
IDEASEED = DATA / "ideaseed" / "ideas.jsonl"   # huggingface.co/datasets/idealand/IdeaSeed
INPUTS = DATA / "inputs"                       # 입력 논문마다 topic.md, followups.json
RUNS = DATA / "runs"                           # 실행마다 폴더 하나 (topic.md 복사본, topic.json, run.log)
S2_KEY_FILE = Path("/home/irteam/.s2_api_key")  # 저장소 밖. 값은 어디에도 출력하지 않는다.

SEED = 20261120                                # 입력 논문을 뽑는 순서

# 새 input 묶음(확인 실험): S2_SET=<이름>을 주면 input · 실행 · label 중간 기록 · 결과 폴더를 그 묶음 것으로 바꾼다.
# 안 주면 전과 같다(기존 30편). AI Scientist 사본, IdeaSeed, hf 캐시는 묶음과 무관하게 같이 쓴다.
SET = os.environ.get("S2_SET", "")
LABELS = DATA / "labels"
if SET:
    RESULTS = RESULTS / "sets" / SET
    INPUTS, RUNS, LABELS = DATA / "sets" / SET / "inputs", DATA / "sets" / SET / "runs", DATA / "sets" / SET / "labels"

for d in (INPUTS, RUNS, RESULTS, LABELS):
    d.mkdir(parents=True, exist_ok=True)


def model_dir(model):
    """ollama/gpt-oss:120b -> gpt-oss-120b"""
    return model.replace("ollama/", "").replace(":", "-").replace("/", "-")


def inputs(which):
    """which: 'smoke' 또는 '1,2,3' 같은 순서 번호 목록 -> inputs.csv 의 그 줄들"""
    import csv
    rows = list(csv.DictReader(open(RESULTS / "inputs.csv", encoding="utf-8")))
    if which == "smoke":
        return [r for r in rows if r["role"] == "smoke"]
    want = set(which.split(","))
    return [r for r in rows if r["role"] == "input" and r["order"] in want]
