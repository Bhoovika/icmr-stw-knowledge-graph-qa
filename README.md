# ICMR STW Knowledge-Graph Clinical Q&A

Hybrid knowledge-graph + vector Q&A over 10 ICMR Standard Treatment Workflows (dengue, DKA, type 2 diabetes,
hypothyroidism, AKI, CKD, UTI, atrial fibrillation, unstable angina/NSTEMI, paediatric hearing impairment).
Guideline information only, not medical advice.

## Architecture
PDF -> page image + text -> Gemini triple extraction (JSON schema) -> validation -> NetworkX graph ->
question -> entity linking -> graph retrieval (2-hop, through severity-class nodes) + FAISS text retrieval ->
grounded answer with [G#]/[V#] citations, or "Not covered in the provided ICMR guidelines."

## Run
pip install -r requirements.txt; put GOOGLE_API_KEY in .env
python src/build_graph.py   # builds data/graph/kg.pkl from data/triples
python src/demo.py          # interactive CLI

## Evaluation (keyword-based scoring, no LLM judge)
[paste both tables, with n for each cell]
Modes: vector (8-line chunks), page (whole best-matching page), graph, hybrid.
Dev questions were used while tuning retrieval; held-out questions [were / were not] run after tuning.

## Data quality
- Extraction is LLM-assisted, validated automatically (no number in a dose/condition is absent from the page text),
  and spot-checked against the PNGs. The dengue page was manually corrected (src/patch_dengue.py).
- Gold keys relaxed after seeing answers: d11 (mucosal bleed), k13 (ICU) [list any others].

## Known limitations
- Evaluation is small, dominated by dengue and DKA; multi-hop and not-covered cells have few questions.
- Some tails are long sentences (ENT page) or unsplit lists; diabetes frequencies sit inside tails.
- DKA page states two different bicarbonate thresholds; the system reports what the page says.
- CKD page yielded only 38 triples [state whether the page is short]. Entity linking is string-based.
- Keyword scoring checks that facts are present, not that nothing wrong is added.