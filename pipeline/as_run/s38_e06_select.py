"""E06: 확인 실험의 새 input 100편을 뽑는다. (plans/E06-confirmation.md 의 "Input을 뽑는 규칙" 그대로)

- 후보: Semantic Scholar 에서 venue 가 ICLR · NeurIPS · ICML 본 학회이고 year 가 2021–2024 인 논문 (인용 40 이상 — 후속 논문 40편의 필요조건).
- 뺀다: 기존 input 30편, IdeaSeed 에 있는 논문 (data/idea/candidates.csv 의 제목).
- 두 묶음: 2021–2022년 50편, 2023–2024년 50편. 묶음마다 후보를 seed 고정으로 섞고, 그 순서대로 조건을 확인해 먼저 통과한 50편.
- 조건: 초록이 있다. 후속 논문(인용 중 methodology 이거나 isInfluential 이고 초록이 있는 것, 같은 논문은 한 번)이 40편 이상.
- 후속 논문이 150편을 넘으면 seed 고정으로 150편만 쓴다 (followups.json 에는 쓰는 것만, 전체 수는 inputs.csv 에).
- Semantic Scholar 기록이 비정상인 논문은 뺀다: 인용 수가 9,000 을 넘거나 (인용 목록을 다 받을 수 없고, 수 자체가 오류일 수 있다),
  참고문헌이 3편 미만으로 잡혀 있다 (Prior works 를 쓸 수 없다).
- topic.md 는 기존과 같은 형식. Prior works (사용자 결정 2026-12-05):
  1) 제목을 소문자로 바꾸고 기호를 뺀 뒤 같은 것은 하나로 합친다 (하나라도 isInfluential 이면 isInfluential).
  2) isInfluential 인 참고문헌을 input 초록과의 embedding 유사도(all-mpnet-base-v2, 참고문헌은 제목) 순으로 최대 8편.
  3) 3편이 안 되면 표시 없는 참고문헌에서 같은 순서로 3편까지 채운다.
  기존 input 은 IdeaSeed 의 related_works 였다 — 새 input 은 IdeaSeed 에 없어서 다르다.
- key 없이도 돈다 (느리다). S2_KEY_FILE 에 key 파일 경로를 주면 쓴다. 받은 응답은 repo 밖 cache 에 두어 다시 돌려도 같은 답이 나온다.

    python s38_e06_select.py            -> data/idea/e06/inputs/<s2 id>/{topic.md, followups.json}, results/E06-confirmation/{inputs.csv, selection_log.csv, selection.json}
"""
import csv
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

import requests

import paths

API = "https://api.semanticscholar.org/graph/v1"
KEYF = Path(os.environ.get("S2_KEY_FILE", str(Path.home() / ".s2_api_key")))
HEAD = {"x-api-key": KEYF.read_text().strip()} if KEYF.exists() and KEYF.read_text().strip() else {}
VENUES = {"International Conference on Learning Representations": "ICLR", "Neural Information Processing Systems": "NeurIPS",
          "International Conference on Machine Learning": "ICML"}
STRATA = {"2021-2022": (2021, 2022), "2023-2024": (2023, 2024)}
PER_STRATUM, MIN_FOLLOW, MAX_FOLLOW, MAX_CIT = 50, 40, 150, 9000
CACHE = paths.REPO.parent / ".cache-study3" / "e06"
DEST = paths.RESULTS / "e06" / "inputs"
OUT = paths.OUT / "E06-confirmation"


def s2(path, **params):
    wait = 1.0 if HEAD else 3.0
    for k in range(200):
        time.sleep(wait)
        try:
            r = requests.get(API + path, headers=HEAD, params=params, timeout=90)
        except requests.RequestException:
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        time.sleep(min(60, 5 * (k + 1)) if r.status_code == 429 else 10)
    raise SystemExit(f"Semantic Scholar 가 계속 실패: {path}")


def cached(name, fn):
    f = CACHE / name
    if f.exists():
        return json.load(open(f, encoding="utf-8"))
    v = fn()
    f.parent.mkdir(parents=True, exist_ok=True)
    json.dump(v, open(f, "w", encoding="utf-8"), ensure_ascii=False)
    return v


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def candidates():
    def fetch():
        out, token = [], None
        while True:
            d = s2("/paper/search/bulk", venue=",".join(VENUES), year="2021-2024", minCitationCount=MIN_FOLLOW,
                   fields="title,year,venue,citationCount,abstract,externalIds", **({"token": token} if token else {}))
            out += d["data"]
            token = d.get("token")
            print("후보 받는 중", len(out), "/", d.get("total"), flush=True)
            if not token:
                return out
    return cached("candidates.json", fetch)


def followups(pid, n_cit):
    def fetch():
        out, off = [], 0
        while off < min(n_cit, MAX_CIT):
            d = s2(f"/paper/{pid}/citations", fields="intents,isInfluential,paperId,title,year,abstract", limit=1000, offset=off)
            if not d or not d.get("data"):
                break
            for c in d["data"]:
                m, inf = "methodology" in (c.get("intents") or []), bool(c.get("isInfluential"))
                p = c.get("citingPaper") or {}
                if (m or inf) and p.get("paperId"):
                    out.append(dict(paperId=p["paperId"], title=p.get("title"), year=p.get("year"), abstract=p.get("abstract"), methodology=m, isInfluential=inf))
            if len(d["data"]) < 1000:
                break
            off += 1000
        return out
    return cached(f"citations/{pid}.json", fetch)


_st = None


def references(pid):
    def fetch():
        d = s2(f"/paper/{pid}/references", fields="isInfluential,title,citationCount", limit=1000) or {}
        return [dict(title=(c.get("citedPaper") or {}).get("title"), citations=(c.get("citedPaper") or {}).get("citationCount") or 0, influential=bool(c.get("isInfluential")))
                for c in d.get("data") or [] if (c.get("citedPaper") or {}).get("title")]
    merged = {}
    for r in cached(f"references/{pid}.json", fetch):                 # 1) 표기만 다른 중복을 합친다. 먼저 나온 표기를 쓴다
        k = norm(r["title"])
        if k:
            m = merged.setdefault(k, dict(title=r["title"], influential=False))
            m["influential"] = m["influential"] or r["influential"]
    return list(merged.values())


def prior_works(refs, abstract):
    global _st
    if _st is None:
        import torch
        from sentence_transformers import SentenceTransformer
        _st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=os.environ.get("S3_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    e = _st.encode([abstract] + [r["title"] for r in refs], normalize_embeddings=True, convert_to_numpy=True)
    for r, v in zip(refs, e[1:]):
        r["sim"] = float(v @ e[0])
    rank = lambda rs: sorted(rs, key=lambda r: (-r["sim"], r["title"]))
    out = rank([r for r in refs if r["influential"]])[:8]               # 2)
    if len(out) < 3:                                                    # 3)
        out += rank([r for r in refs if not r["influential"]])[:3 - len(out)]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cand = candidates()
    old_ids = {r["s2_id"] for r in csv.DictReader(open(paths.RESULTS / "inputs.csv", encoding="utf-8"))}
    seed_titles = {norm(r["title"]) for r in csv.DictReader(open(paths.RESULTS / "candidates.csv", encoding="utf-8"))}
    counts = dict(received=len(cand))
    cand = [c for c in cand if c.get("venue") in VENUES]
    counts["main_venue"] = len(cand)
    cand = [c for c in cand if c["paperId"] not in old_ids]
    counts["not_old_input"] = len(cand)
    cand = [c for c in cand if norm(c["title"]) not in seed_titles]
    counts["not_in_ideaseed"] = len(cand)
    log, picked = [], []
    if DEST.exists():
        shutil.rmtree(DEST)                                             # 받아 둔 응답으로 처음부터 다시 쓴다
    for sname, (y0, y1) in STRATA.items():
        pool = sorted((c for c in cand if c.get("year") and y0 <= c["year"] <= y1), key=lambda c: c["paperId"])
        counts[f"pool_{sname}"] = len(pool)
        random.Random(f"{paths.SEED}|e06|{sname}").shuffle(pool)
        n = 0
        for pos, c in enumerate(pool):
            if n >= PER_STRATUM:
                break
            rec = dict(stratum=sname, pos=pos, s2_id=c["paperId"], title=c["title"], year=c["year"], venue=VENUES[c["venue"]], citations=c["citationCount"],
                       reason="", n_followups="", n_method="", n_influential="")
            if not (c.get("abstract") or "").strip():
                rec["reason"] = "no_abstract"
            elif c["citationCount"] > MAX_CIT:
                rec["reason"] = "abnormal_citations"
            else:
                seen = {}
                for x in followups(c["paperId"], c["citationCount"]):
                    if (x.get("abstract") or "").strip():
                        seen.setdefault(x["paperId"], x)
                fol = list(seen.values())
                rec.update(n_followups=len(fol), n_method=sum(x["methodology"] for x in fol), n_influential=sum(x["isInfluential"] for x in fol))
                refs = references(c["paperId"]) if len(fol) >= MIN_FOLLOW else []
                if len(fol) < MIN_FOLLOW:
                    rec["reason"] = "few_followups"
                elif len(refs) < 3:
                    rec["reason"] = "few_references"
                else:
                    n += 1
                    rec["reason"] = "picked"
                    use = fol if len(fol) <= MAX_FOLLOW else random.Random(f"{paths.SEED}|e06|cap|{c['paperId']}").sample(sorted(fol, key=lambda x: x["paperId"]), MAX_FOLLOW)
                    pw = prior_works(refs, c["abstract"].strip())
                    d = DEST / c["paperId"]
                    d.mkdir(parents=True, exist_ok=True)
                    json.dump(use, open(d / "followups.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                    (d / "topic.md").write_text(f"# Title: {c['title']}\n\n## Abstract\n{c['abstract'].strip()}\n\n## Prior works\n" + "\n".join(f"- {w['title']}" for w in pw) + "\n", encoding="utf-8")
                    picked.append(dict(order=100 + len(picked) + 1, role="input", stratum=sname, paper_id=c["paperId"], title=c["title"], s2_id=c["paperId"], year=c["year"], venue=VENUES[c["venue"]],
                                       citations=c["citationCount"], n_followups=len(fol), n_followups_used=len(use), n_method=rec["n_method"], n_influential=rec["n_influential"],
                                       n_prior_works=len(pw), n_prior_influential=sum(w["influential"] for w in pw), n_references=len(refs),
                                       url=f"https://www.semanticscholar.org/paper/{c['paperId']}"))
                    print(f"[{sname}] {n}/{PER_STRATUM} (확인 {pos + 1}편째) {c['title'][:60]} | 후속 {len(fol)}", flush=True)
            log.append(rec)
        counts[f"checked_{sname}"], counts[f"picked_{sname}"] = sum(r["stratum"] == sname for r in log), n
    for name, rows in (("inputs.csv", picked), ("selection_log.csv", log)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    reasons = {}
    for r in log:
        reasons.setdefault(r["stratum"], {}).setdefault(r["reason"], 0)
        reasons[r["stratum"]][r["reason"]] += 1
    json.dump(dict(rule=dict(venues=list(VENUES.values()), strata=STRATA, per_stratum=PER_STRATUM, min_followups=MIN_FOLLOW, max_followups_used=MAX_FOLLOW, seed=paths.SEED,
                             with_key=bool(HEAD)), counts=counts, reasons=reasons), open(OUT / "selection.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(counts, reasons)


if __name__ == "__main__":
    main()
