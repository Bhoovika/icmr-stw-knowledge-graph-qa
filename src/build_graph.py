import json, re, pickle, pathlib, difflib
from collections import Counter, defaultdict
import networkx as nx

TRIPLES = pathlib.Path("data/triples")
OUT = pathlib.Path("data/graph"); OUT.mkdir(parents=True, exist_ok=True)

SYNONYMS = {
    "serum creatinine": "creatinine",
    "echo": "echocardiography",
    "ticagralor": "ticagrelor",
    "electrocardiogram": "ecg",
    "dengue": "dengue fever",
    "dka": "diabetic ketoacidosis",
    "t2dm": "type 2 diabetes mellitus",
    "diabetes mellitus type 2": "type 2 diabetes mellitus",
    "aki": "acute kidney injury",
    "ckd": "chronic kidney disease",
    "uti": "urinary tract infection",
    "iv fluids": "intravenous fluids",
    "colloids": "colloid",

    "packed red cells": "packed red cell",

    # Approved spelling and formatting variants
    "antisnake venom": "anti-snake venom",
    "chills": "chill",
    "hemograms": "hemogram",
    "pharmacological cardio version": "pharmacological cardioversion",
    "re-vascularization": "revascularization",
    "systemic diseases": "systemic disease",
    "troponins": "troponin",
    "costovertebral tenderness": "costovertebral angle tenderness",
    "trimethoprim / sulfamethoxazole": "trimethoprim sulfamethoxazole",
    "trimethoprim sulphamethoxazole": "trimethoprim sulfamethoxazole",

    # Ringer's lactate spelling
    "ringers lactate": "ringer lactate",
}

DOSE_RE = re.compile(
    r"\s*\(?\b\d+(\.\d+)?\s*(mg|mcg|µg|g|ml|l|iu|units?|meq|mmol)(/[a-z]+)?\b.*$",
    re.IGNORECASE,
)

DOSE_TYPES = {"Drug", "Fluid", "BloodProduct"}

def norm(name: str, ntype: str = None) -> str:
    s = name.strip().lower().replace("'", "").replace("’", "")

    if ntype in DOSE_TYPES:
        s = DOSE_RE.sub("", s)

    s = re.sub(r"[^\w\s/<>%.\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    return SYNONYMS.get(s, s)

# ---------- cleanup ----------
SPLITS = {   # exact lowercase tail -> (new tails, extra condition)
 "prothrombin time, inr": (["prothrombin time", "inr"], None),
 "hr uncontrolled or chf or angina": (["hr uncontrolled", "chf", "angina"], None),
 "pill in pocket (flecainide or propafenone)": (["flecainide", "propafenone"], "pill in pocket"),
 "alcoholism or binge drinking": (["alcoholism", "binge drinking"], None),
 "myo-pericarditis or acs": (["myo-pericarditis", "acs"], None),
 "pneumonitis or pulmonary embolism": (["pneumonitis", "pulmonary embolism"], None),
 "dizziness, near syncope or syncope": (["dizziness", "near syncope", "syncope"], None),
 "dry skin and cold intolerance": (["dry skin", "cold intolerance"], None),
 "muscle weakness and cramps": (["muscle weakness", "cramps"], None),
 "difficulty concentration and poor memory": (["difficulty concentration", "poor memory"], None),
 "ft4 or t4 levels and tsh": (["ft4", "t4", "tsh"], None),
 "chill and rigors": (["chill", "rigors"], None),
 "skin, oral cavity, foot": (["skin", "oral cavity", "foot"], None),
 "lft/ alt, ast": (["lft", "alt", "ast"], None),
 "osmotic symptoms (polyuria, polydipsia, polyphagia, nocturia)":
     (["polyuria", "polydipsia", "polyphagia", "nocturia"], "osmotic symptoms"),
}

def split_tails(triples):
    out = []
    for t in triples:
        tails, cond = SPLITS.get(t["tail"].lower().strip(), (None, None))
        if tails and t["relation"] != "ADVICE":
            out += [{**t, "tail": x, "condition": cond or t.get("condition")} for x in tails]
        else:
            out.append(t)
    return out

STATE_RELS = {"HAS_SEVERITY_CLASS", "HAS_SHOCK_STATE"}
ACTION_TYPES = {"Fluid", "Drug", "BloodProduct", "Procedure"}
DOSE_PREFIX = re.compile(r"^(rl|ns|colloids?|crystalloids?)\s+(?=\d)", re.I)

def clean_file(triples):
    triples = split_tails(triples)
    states = {t["tail"].lower().strip() for t in triples if t["relation"] in STATE_RELS}
    out = []
    for t in triples:
        t = dict(t)
        if t["relation"] == "NEXT_STEP" and t.get("tail_type") in ACTION_TYPES:
            t["relation"] = "TREATED_WITH"
        if t.get("dosage"):
            t["dosage"] = DOSE_PREFIX.sub("", t["dosage"])
        cond = (t.get("condition") or "").lower().strip()

        # Existing generic severity-state re-heading
        if cond in states and t["relation"] not in STATE_RELS:
            t["head"], t["head_type"], t["condition"] = (
                cond, "SeverityClass", None
            )

        # Page-specific correction: compensated shock
        if (
            t.get("section") == "COMPENSATED SHOCK"
            and t["relation"] in {
                "TREATED_WITH",
                "NEXT_STEP",
                "EVALUATE_FOR",
                "MONITORED_BY",
            }
        ):
            t["head"] = "compensated shock"
            t["head_type"] = "SeverityClass"

            if t.get("condition") == "compensated shock":
                t["condition"] = None

        # Page-specific correction: hypotensive shock
        if (
            t.get("section") == "HYPOTENSIVE SHOCK"
            and t["relation"] in {
                "NEXT_STEP",
                "EVALUATE_FOR",
                "MONITORED_BY",
            }
        ):
            t["head"] = "hypotensive shock"
            t["head_type"] = "SeverityClass"
        if t["tail"].lower().strip() in {"platelet", "platelets"}:
            t["tail"] = ("platelet transfusion" if t.get("tail_type") == "BloodProduct"
                         else "platelet count")
        if t["relation"] == "PROCEDURE":
            t["relation"] = "TREATED_WITH"
            t["condition"] = (
                t.get("condition")
                or f"at {str(t.get('section') or '').lower()}"
            )
        out.append(t)
    return out

def load_triples():
    rows = []
    for f in sorted(TRIPLES.glob("*.json")):
        data = json.loads(f.read_text())
        triples = data["triples"] if isinstance(data, dict) else data
        rows += [t for t in clean_file(triples)
                 if t.get("head") and t.get("tail") and t.get("relation")]
    return rows

def inspect_invalid_relations(G):

    print("\nInvalid PROCEDURE relations:")

    found = False

    for u, v, d in G.edges(data=True):

        if d["relation"] == "PROCEDURE":

            found = True

            print("\nHead:", u)
            print("Tail:", v)
            print("Source:", d["source"])
            print("Section:", d["section"])
            print("Evidence:", d["evidence"])

    if not found:
        print("No PROCEDURE relations found.")

# ---------- graph ----------
def build():
    rows = load_triples()
    type_votes = defaultdict(Counter)
    G = nx.MultiDiGraph()
    seen = set()

    for t in rows:
        h, tl = norm(t["head"], t.get("head_type")), norm(t["tail"], t.get("tail_type"))
        if not h or not tl or h == tl:
            continue
        type_votes[h][t.get("head_type", "Unknown")] += 1
        type_votes[tl][t.get("tail_type", "Unknown")] += 1
        key = (h, t["relation"], tl,
               (t.get("condition") or "").lower().strip(),
               (t.get("dosage") or "").lower().strip(),
               t.get("step"))
        if key in seen:
            continue
        seen.add(key)
        G.add_edge(
            h, tl,
            relation=t["relation"],
            condition=t.get("condition"),
            dosage=t.get("dosage"),
            step=t.get("step"),
            section=t.get("section"),
            evidence=t.get("evidence"),
            source=t.get("source"),
        )

    for node in G.nodes:
        G.nodes[node]["type"] = type_votes[node].most_common(1)[0][0]
    return G, len(rows)

def report(G, n_raw):
    print(f"Raw triples: {n_raw} -> edges after dedupe: {G.number_of_edges()}, nodes: {G.number_of_nodes()}")
    print("\nNode types:", Counter(d["type"] for _, d in G.nodes(data=True)))
    print("Relations:", Counter(d["relation"] for _, _, d in G.edges(data=True)))

    src = defaultdict(set)

    for u, v, d in G.edges(data=True):

        if G.nodes[u].get("type") == "Advice":
            continue

        if G.nodes[v].get("type") == "Advice":
            continue

        src[u].add(d["source"])
        src[v].add(d["source"])
    shared = sorted(((n, len(s)) for n, s in src.items() if len(s) > 1), key=lambda x: -x[1])
    print("\nNodes appearing in 2+ guidelines (top 15):")
    for n, c in shared[:15]:
        print(f"  {n}: {c}")

    names = sorted(G.nodes)
    print("\nPossible duplicates to review (add to SYNONYMS if truly the same):")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if difflib.SequenceMatcher(None, a, b).ratio() > 0.88:
                print(f"  '{a}'  ~  '{b}'")

def what_is(G, entity, relation):
    entity = norm(entity)
    if entity not in G:
        print(f"  '{entity}' not in graph")
        return
    for _, tail, d in G.out_edges(entity, data=True):
        if d["relation"] == relation:
            extra = f" | if {d['condition']}" if d["condition"] else ""
            dose = f" | {d['dosage']}" if d["dosage"] else ""
            print(f"  {entity} -[{relation}]-> {tail}{extra}{dose}  [{d['source']}]")

if __name__ == "__main__":

    G, n_raw = build()

    report(G, n_raw)

    inspect_invalid_relations(G)

    pickle.dump(G, open(OUT / "kg.pkl", "wb"))

    print("\nSanity queries:")

    what_is(G, "dengue fever", "TREATED_WITH")

    what_is(G, "compensated shock", "TREATED_WITH")

    what_is(G, "hypotensive shock", "TREATED_WITH")

    what_is(G, "diabetic ketoacidosis", "DIAGNOSED_BY")