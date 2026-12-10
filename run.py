"""Recompute the main-sample rows of Table 1 from the stored paradigm labels.

    python run.py                    # main comparison
    python run.py --title-abstract   # ideas summarized from title and abstract only
    python run.py --labels work/labels.jsonl   # labels made with pipeline/ (see README)

For every seed paper, n = 20 outputs are drawn without replacement from the human papers and from the
AI ideas, R = 1,000 times. In each round alpha = exp(mean within-seed Shannon entropy of the paradigm
labels); the reported alpha is the mean over rounds. The interval of the human minus AI difference is a
paired leave-one-seed-out jackknife with a Student t quantile. Only the standard library is used.

The identifiers in the data files (for example "gpt-oss-120b__fix1") are kept as stored: they enter the
random seeds and the order of the pools, so renaming them would change the third decimal.
"""
import argparse
import csv
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "main_sample"
SEED = 20261120
ROUNDS, N = 1000, 20
JUDGES = ("qwen", "gemma")                          # Qwen3.5 122B, Gemma 4 31B
HUMAN = "human"
SYSTEMS = ("gpt-oss-120b__fix1", "qwen3.5-122b__fix1")   # AI Scientist v2 with each backbone LLM
LABEL_SETS = {"two": lambda r: (r["primary"], r["secondary"]), "one": lambda r: (r["primary"],)}


def read_jsonl(path):
    """One row per line. A later row for the same judge and output replaces an earlier one."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return list({(r["judge"], r["model"], r["paper_id"], str(r["item"])): r for r in rows}.values())


def load_labels(rows, pick):
    """-> pools[source][seed] = outputs labeled by both judges, in a fixed order."""
    lab = {}
    for r in rows:
        if r["ok"]:
            lab.setdefault((r["model"], r["paper_id"], str(r["item"])), {})[r["judge"]] = pick(r)
    pools = defaultdict(lambda: defaultdict(list))
    for (source, seed, item), v in sorted(lab.items()):
        if all(j in v for j in JUDGES):
            pools[source][seed].append(dict(v, id=item))
    return pools


def entropy(outputs, judge):
    """Shannon entropy of the label weights. The labels of one output share its weight equally."""
    c = Counter()
    for x in outputs:
        for label in x[judge]:
            c[label] += 2 // len(x[judge])
    total = sum(c.values())
    return -sum(v / total * math.log(v / total) for v in c.values() if v)


def estimate(pool, seeds, judge, rng):
    """-> alpha and its leave-one-seed-out values, both averaged over the same rounds."""
    m = len(seeds)
    alpha, loo = 0.0, [0.0] * m
    for _ in range(ROUNDS):
        hs = [entropy(rng.sample(pool[s], N), judge) for s in seeds]
        tot = sum(hs)
        alpha += math.exp(tot / m) / ROUNDS
        for i, h in enumerate(hs):
            loo[i] += math.exp((tot - h) / (m - 1)) / ROUNDS
    return alpha, loo


def t_quantile(p, df):
    """Quantile of the Student t distribution (numerical integration and bisection)."""
    k = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    pdf = lambda x: k * (1 + x * x / df) ** (-(df + 1) / 2)  # noqa: E731

    def cdf(x, n=2000):
        h = x / n
        return 0.5 + h / 3 * (pdf(0) + pdf(x) + sum((4 if i % 2 else 2) * pdf(i * h) for i in range(1, n)))

    lo, hi = 0.0, 200.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


def compare(pools, system, seeds, judge, label_set):
    """Human minus AI difference in alpha with its 95% jackknife interval."""
    seeds = [s for s in seeds if len(pools[HUMAN].get(s, [])) >= N and len(pools[system].get(s, [])) >= N]
    m = len(seeds)
    rng = lambda source: random.Random(f"{SEED}|e06|main|{label_set}|{judge}|{source}")  # noqa: E731
    a_h, loo_h = estimate(pools[HUMAN], seeds, judge, rng(HUMAN))
    a_s, loo_s = estimate(pools[system], seeds, judge, rng(system))
    d, d_loo = a_h - a_s, [x - y for x, y in zip(loo_h, loo_s)]
    mean = sum(d_loo) / m
    se = math.sqrt((m - 1) / m * sum((v - mean) ** 2 for v in d_loo))
    t = t_quantile(0.975, m - 1)
    return dict(analysis="main", labels=label_set, system=system, judge=judge, inputs=m, human_alpha=round(a_h, 3), system_alpha=round(a_s, 3),
                diff=round(d, 3), lo95=round(d - t * se, 3), hi95=round(d + t * se, 3), se=round(se, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--title-abstract", action="store_true", help="use the idea labels of the title-and-abstract check")
    ap.add_argument("--labels", default=DATA / "labels.jsonl.gz", help="label file (default: the stored labels)")
    ap.add_argument("--out", help="also write the rows to this CSV file")
    args = ap.parse_args()

    seeds = [r["paper_id"] for r in sorted(csv.DictReader(open(DATA / "seeds.csv", encoding="utf-8")), key=lambda r: int(r["order"]))]
    rows = read_jsonl(args.labels)
    if args.title_abstract:
        rows = [r for r in rows if r["model"] == HUMAN] + read_jsonl(DATA / "labels_ideas_title_abstract.jsonl.gz")

    out = []
    print(f"{'labels':7}{'AI ideas':22}{'judge':7}{'seeds':>6}{'human':>8}{'AI':>8}{'diff':>8}   95% interval")
    for label_set, pick in LABEL_SETS.items():
        pools = load_labels(rows, pick)
        for system in SYSTEMS:
            for judge in JUDGES:
                if not pools[system]:
                    continue
                r = compare(pools, system, seeds, judge, label_set)
                out.append(r)
                print(f"{label_set:7}{system:22}{judge:7}{r['inputs']:>6}{r['human_alpha']:>8.3f}{r['system_alpha']:>8.3f}{r['diff']:>8.3f}   [{r['lo95']:.3f}, {r['hi95']:.3f}]")
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
