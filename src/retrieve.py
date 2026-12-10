import os, re, sys, json, pickle, pathlib, difflib
import numpy as np, faiss
from typing import TypedDict, List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, END
from build_graph import SYNONYMS
import time, hashlib

load_dotenv()
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

EMBED_MODEL = "gemini-embedding-001"
GEN_MODELS = [
    "gemini-3.5-flash-lite",     # confirmed working on your key (it produced the dengue extraction)
    "gemini-3.5-flash",
    "gemini-flash-latest",       # alias, tracks the current Flash model
    "gemini-3.1-flash-lite",
]
PAGES = pathlib.Path("data/pages")
VEC = pathlib.Path("data/vector"); VEC.mkdir(parents=True, exist_ok=True)
NOT_COVERED = "Not covered in the provided ICMR guidelines."

G = pickle.load(open("data/graph/kg.pkl", "rb"))

# ---------------- vector side (FAISS over page text) ----------------
EMB_CACHE = VEC / "emb_cache.json"

def _embed_batch(texts, task):
    for _ in range(6):
        try:
            r = client.models.embed_content(
                model=EMBED_MODEL, contents=texts,
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=768))
            return [e.values for e in r.embeddings]
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                if "PerDay" in msg or "per day" in msg.lower():
                    raise                          # daily quota: waiting won't help
                print("  embedding rate limit, waiting 30s")
                time.sleep(30)
            else:
                raise
    raise RuntimeError("embedding rate limit did not clear")

def embed(texts, task):
    cache = json.loads(EMB_CACHE.read_text()) if EMB_CACHE.exists() else {}
    keys = [hashlib.md5((task + t).encode()).hexdigest() for t in texts]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    for s in range(0, len(todo), 20):
        batch = todo[s:s + 20]
        for i, v in zip(batch, _embed_batch([texts[i] for i in batch], task)):
            cache[keys[i]] = v
        EMB_CACHE.write_text(json.dumps(cache))      # progress survives a crash
        if s + 20 < len(todo):
            time.sleep(15)                           # stay under 100 requests/min
    a = np.array([cache[k] for k in keys], dtype="float32")
    faiss.normalize_L2(a)
    return a

def make_chunks():
    chunks = []
    for f in sorted(PAGES.glob("*.txt")):
        lines = [l.strip() for l in f.read_text().splitlines() if l.strip()]
        for i in range(0, len(lines), 5):                 # 8-line windows, stride 5
            chunks.append({"source": f"{f.stem}.pdf", "text": " ".join(lines[i:i + 8])})
    return chunks

_INDEX = {}
def get_index():
    if not _INDEX:
        cp, ip = VEC / "chunks.json", VEC / "index.faiss"
        if cp.exists() and ip.exists():
            _INDEX["chunks"], _INDEX["faiss"] = json.loads(cp.read_text()), faiss.read_index(str(ip))
        else:
            chunks = make_chunks()
            vecs = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
            idx = faiss.IndexFlatIP(vecs.shape[1]); idx.add(vecs)
            cp.write_text(json.dumps(chunks)); faiss.write_index(idx, str(ip))
            _INDEX["chunks"], _INDEX["faiss"] = chunks, idx
    return _INDEX["chunks"], _INDEX["faiss"]

def vector_search(q, k=5):
    chunks, idx = get_index()
    _, ids = idx.search(embed([q], "RETRIEVAL_QUERY"), k)
    return [f"[V{n+1}] source: {chunks[i]['source']} | {chunks[i]['text']}"
            for n, i in enumerate(ids[0]) if i >= 0]

def page_search(q):
    chunks, idx = get_index()
    _, ids = idx.search(embed([q], "RETRIEVAL_QUERY"), 5)
    srcs = [chunks[i]["source"] for i in ids[0] if i >= 0]
    top = max(set(srcs), key=srcs.count)                  # most frequent source among top chunks
    text = (PAGES / top.replace(".pdf", ".txt")).read_text()
    return [f"[V1] source: {top} | {text}"]

# ---------------- graph side ----------------
LINKABLE = {n for n, d in G.nodes(data=True)
            if d["type"] not in ("Advice", "Criterion") and len(n) >= 3}

def _toks(s):
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in re.findall(r"[a-z0-9]+", s)}

def link_entities(q):
    ql = " " + re.sub(r"[^\w\s/<>%.\-]", " ", q.lower().replace("'", "")) + " "
    found = []
    for n in sorted(LINKABLE, key=len, reverse=True):          # longest names first
        pat = rf"(?<!\w){re.escape(n)}(?:e?s)?(?!\w)"           # allows plurals: nsaid -> nsaids
        if re.search(pat, ql):
            found.append(n)
            ql = re.sub(pat, " ", ql)
    for k, v in SYNONYMS.items():                              # abbreviations: dka, ckd, ...
        if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", ql) and v in G and v not in found:
            found.append(v)
    qt = _toks(ql)                                             # word-order-insensitive match
    for n in sorted(LINKABLE, key=len, reverse=True):
        nt = _toks(n)
        if n not in found and len(nt) >= 2 and len(n) >= 8 and nt <= qt:
            found.append(n)
    if not found:                                              # fuzzy fallback on 1-3 word grams
        w = ql.split()
        grams = {" ".join(w[i:i + n]) for n in (1, 2, 3) for i in range(len(w) - n + 1)}
        for g in grams:
            m = difflib.get_close_matches(g, LINKABLE, n=1, cutoff=0.88)
            if m and m[0] not in found:
                found.append(m[0])
    return found[:8]

INTENT = {
    r"treat|manage|drug|dose|give|given|fluid|therapy|medicat": {"TREATED_WITH", "CONTRAINDICATED_IN", "ADVICE"},
    r"avoid|contraindic|can .* be used|safe": {"CONTRAINDICATED_IN", "TREATED_WITH"},
    r"diagnos|test|investigat|lab|confirm": {"DIAGNOSED_BY"},
    r"symptom|sign|suspect|present": {"HAS_SYMPTOM", "HAS_WARNING_SIGN", "HAS_RISK_FACTOR", "HAS_CRITERION"},
    r"refer": {"REFER_IF"},
    r"discharge": {"DISCHARGE_IF"},
    r"monitor|follow": {"MONITORED_BY"},
    r"look for|evaluate|no improvement": {"EVALUATE_FOR", "TREATED_WITH"},
}

def graph_search(q, ents, cap=40):
    wanted = set()
    for pat, rels in INTENT.items():
        if re.search(pat, q.lower()):
            wanted |= rels
    seen, rows = set(), []
    def add(u, v, k, d):
        if (u, v, k) not in seen:
            seen.add((u, v, k)); rows.append((u, v, d))
    for e in ents:
        for u, v, k, d in G.out_edges(e, keys=True, data=True): add(u, v, k, d)
        for u, v, k, d in G.in_edges(e, keys=True, data=True): add(u, v, k, d)
    # hop 2: pass through severity/shock-state nodes (paracetamol hangs off 'dengue without warning signs')
    states = {n for u, v, _ in rows for n in (u, v) if G.nodes[n]["type"] == "SeverityClass"}
    for s in states:
        for u, v, k, d in G.out_edges(s, keys=True, data=True): add(u, v, k, d)

    def score(r):
        u, v, d = r
        return (2 * (u in ents) + 2 * (v in ents) + 3 * (d["relation"] in wanted)
                + 2 * (u in states) + (1 if d.get("condition") is not None else 0))
    rows = sorted(rows, key=score, reverse=True)[:cap]

    lines = []
    for i, (u, v, d) in enumerate(rows, 1):
        s = f"[G{i}] {u} -{d['relation']}-> {v}"
        if d.get("condition"): s += f" | condition: {d['condition']}"
        if d.get("dosage"): s += f" | dose: {d['dosage']}"
        s += f" | source: {d['source']} | evidence: \"{d.get('evidence')}\""
        lines.append(s)
    return lines

# ---------------- answer ----------------
PROMPT = """You answer clinical questions strictly from the ICMR Standard Treatment Workflow (STW) context below.
Rules:
- Use ONLY the context. Do not add medical knowledge from memory.
- Copy doses, thresholds and units exactly as written in the context.
- Cite every claim with its tags, e.g. [G3] or [V2].
- Keep conditions with their actions (e.g. dose only "if no improvement after 1 hr").
- If the context does not answer the question, reply exactly: {nc}
- This is guideline information, not personal medical advice.

CONTEXT:
{ctx}

QUESTION: {q}
ANSWER:"""

def generate(prompt):
    for m in GEN_MODELS:
        try:
            r = client.models.generate_content(
                model=m, contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=2048))
            return r.text
        except Exception as e:
            print(f"  {m} failed: {str(e)[:120]}")
    raise RuntimeError("all generation models failed")

# ---------------- LangGraph flow ----------------
class S(TypedDict, total=False):
    question: str; mode: str; entities: List[str]
    graph_ctx: List[str]; vec_ctx: List[str]; answer: str

def n_link(s):
    return {"entities": link_entities(s["question"]) if s["mode"] in ("hybrid", "graph") else []}

def n_graph(s):
    if s["mode"] not in ("hybrid", "graph") or not s["entities"]:
        return {"graph_ctx": []}
    return {"graph_ctx": graph_search(s["question"], s["entities"])}

def n_vec(s):
    if s["mode"] == "graph":
        return {"vec_ctx": []}
    return {"vec_ctx": page_search(s["question"]) if s["mode"] == "page" else vector_search(s["question"])}

def n_answer(s):
    ctx = s["graph_ctx"] + s["vec_ctx"]
    if not ctx:
        return {"answer": NOT_COVERED}                    # no retrieval hit: never call the LLM
    return {"answer": generate(PROMPT.format(nc=NOT_COVERED, ctx="\n".join(ctx), q=s["question"]))}

wf = StateGraph(S)
for name, fn in [("link", n_link), ("graph", n_graph), ("vector", n_vec), ("answer", n_answer)]:
    wf.add_node(name, fn)
wf.set_entry_point("link")
wf.add_edge("link", "graph"); wf.add_edge("graph", "vector"); wf.add_edge("vector", "answer")
wf.add_edge("answer", END)
APP = wf.compile()

def ask(question, mode="hybrid"):          # mode: hybrid | graph | vector
    return APP.invoke({"question": question, "mode": mode})

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Can NSAIDs be used in dengue?"
    out = ask(q)
    print("Entities:", out["entities"])
    print(f"Graph edges: {len(out['graph_ctx'])} | vector chunks: {len(out['vec_ctx'])}\n")
    print(out["answer"])