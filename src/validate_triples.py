import json, re, pathlib

PAGES = pathlib.Path("data/pages")
NUM = re.compile(r"\d+(?:[.,]\d+)*")

def nums(s):
    return {n.replace(",", "").replace(".", "") for n in NUM.findall(s or "")}

for f in sorted(pathlib.Path("data/triples").glob("*.json")):
    d = json.loads(f.read_text())
    page_text = (PAGES / f"{f.stem}.txt").read_text()
    page_nums = nums(page_text)
    flags = []

    covered = {t.get("section") for t in d["triples"]}
    for s in d["sections"]:
        if s not in covered:
            flags.append(f"NO TRIPLES for section: {s}")

    for t in d["triples"]:
        for field in ("dosage", "condition"):
            bad = nums(t.get(field)) - page_nums
            if bad:
                flags.append(f"{field} numbers {bad} not on page: {t['head']} -> {t['tail']} | {t.get(field)}")

        if t["relation"] in {"REFER_IF", "DISCHARGE_IF"} and not t.get("condition"):
            flags.append(f"missing condition: {t['head']} -> {t['tail']}")

        if t.get("dosage") and not re.search(r"\d", t["dosage"]):
            flags.append(f"dosage has no number: {t['dosage']}")

        # new checks
        if t["relation"] != "ADVICE" and re.search(r",| & | and | or ", t["tail"]):
            flags.append(f"possibly unsplit list: {t['head']} -> {t['tail']}")

        if (t["relation"] == "TREATED_WITH" and t.get("tail_type") == "BloodProduct"
                and not t.get("condition")):
            flags.append(f"unconditional blood product: {t['head']} -> {t['tail']}")

    print(f"\n{f.stem}: {len(d['triples'])} triples, {len(d['sections'])} sections, {len(flags)} flags")
    for x in flags:
        print("  !", x)