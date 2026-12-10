import json, re, time, pathlib
from collections import defaultdict
from retrieve import ask

EVAL = pathlib.Path("data/eval")
QS = json.loads((EVAL / "questions.json").read_text())
CACHE_P = EVAL / "answers.json"
cache = json.loads(CACHE_P.read_text()) if CACHE_P.exists() else {}
MODES = ["vector", "page", "graph", "hybrid"]
NC = ["not covered", "not specified", "does not specify", "does not mention", "no information", "not provided"]

def norm(s):
    return re.sub(r"[\s,.]", "", s.lower())

def score(q, ans):
    a = norm(ans)
    if q["type"] == "not_covered":
        ok = any(norm(p) in a for p in NC)
        return float(ok), ok
    groups = q["must_include"]
    hit = sum(any(norm(alt) in a for alt in g) for g in groups)
    bad = any(norm(x) in a for x in q.get("must_not_include", []))
    return hit / len(groups), (hit == len(groups) and not bad)

# 1. run (answers are cached, so re-runs are free)
for q in QS:
    for m in MODES:
        key = f"{m}||{q['question']}"
        if key in cache:
            continue
        try:
            out = ask(q["question"], m)
            cache[key] = {"answer": out["answer"], "entities": out.get("entities", [])}
            CACHE_P.write_text(json.dumps(cache, indent=2, ensure_ascii=False))
        except Exception as e:
            print(f"  skipped {q['id']} [{m}]: {str(e)[:100]}")
            continue
        time.sleep(3)

# 2. score
agg = defaultdict(lambda: defaultdict(list))
fails = defaultdict(list)
for q in QS:
    for m in MODES:
        c = cache.get(f"{m}||{q['question']}")
        if not c:
            continue
        frac, ok = score(q, c["answer"])
        cited = bool(re.search(r"\[[GV]\d+", c["answer"]))
        agg[m][q["type"]].append((frac, ok, cited))
        agg[m]["all"].append((frac, ok, cited))
        if not ok:
            fails[m].append(q["id"])

def pct(xs, i):
    return f"{100 * sum(x[i] for x in xs) / len(xs):.0f}%" if xs else "-"

lines = ["| Mode | Pass (all) | Avg coverage | Pass single | Pass multihop | Pass not-covered | Cited |",
         "|---|---|---|---|---|---|---|"]
for m in MODES:
    a = agg[m]
    ans = [x for t in ("single", "multihop") for x in a[t]]
    lines.append(f"| {m} | {pct(a['all'],1)} | {pct(a['all'],0)} | {pct(a['single'],1)} | "
                 f"{pct(a['multihop'],1)} | {pct(a['not_covered'],1)} | {pct(ans,2)} |")
table = "\n".join(lines)
print(table)
for m in MODES:
    print(f"\nFailed [{m}]: {fails[m]}")
(EVAL / "results.md").write_text(table + "\n")