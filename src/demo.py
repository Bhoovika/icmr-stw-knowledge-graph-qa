from retrieve import ask

print("ICMR STW Clinical Q&A (type 'quit' to exit). Guideline information only, not medical advice.\n")
while True:
    q = input("Question> ").strip()
    if q.lower() in ("quit", "exit", ""):
        break
    out = ask(q, "hybrid")
    print(f"\nLinked entities: {out['entities']}")
    print(f"Evidence used: {len(out['graph_ctx'])} graph edges, {len(out['vec_ctx'])} text chunks\n")
    print(out["answer"])
    if "not covered" not in out["answer"].lower()[:80]:
        print("\nSources:")
        for line in (out["graph_ctx"] + out["vec_ctx"])[:6]:
            print("  ", line[:200])
    print()