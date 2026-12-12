import os, json, time, pathlib
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
import random

load_dotenv()
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest", "gemini-3.1-flash-lite"]
PAGES = pathlib.Path("data/pages")
OUT = pathlib.Path("data/triples"); OUT.mkdir(parents=True, exist_ok=True)

PROMPT = """You are building a clinical knowledge graph from an ICMR Standard Treatment Workflow (STW).
You get the page IMAGE (flowchart) and the page TEXT. Use the image for flow/decision logic and
the text for exact spellings, numbers and units. A diagonal watermark crosses the image; ignore it.

Return ONE JSON object with exactly three keys: "meta", "sections", "triples".

"meta": {"title": str, "icd10": str or null, "version_date": str or null}  (copied from the page header)

"sections": list of EVERY box/heading/region on the page (e.g. "Symptoms", "Warning signs",
  "Compensated shock", "Hypotensive shock", "Investigations - essential", "Referral reasons",
  "Packed red cells", "Platelets", "Discharge criteria"). Do this first and miss nothing.

"triples": list of objects with:
- section: one of the names in "sections"
- head, head_type, relation, tail, tail_type
    types: Condition, Symptom, WarningSign, Investigation, Drug, Fluid, BloodProduct, Procedure,
           RiskFactor, ReferralCriteria, Criterion, Advice, SeverityClass
    relation: HAS_SYMPTOM, HAS_WARNING_SIGN, HAS_RISK_FACTOR, HAS_SEVERITY_CLASS, HAS_SHOCK_STATE,
           DIAGNOSED_BY, TREATED_WITH, CONTRAINDICATED_IN, REFER_IF, MONITORED_BY, EVALUATE_FOR,
           DISCHARGE_IF, NEXT_STEP, ADVICE
- condition: the full rule under which this applies (thresholds, clinical criteria, timing such as
  "after every hour", "assessment at 2nd hour", "no improvement"). REQUIRED for any triple under a
  decision, branch, or shock/severity heading; include the diagnostic criteria written under the
  heading. null only if truly unconditional.
- dosage: ONLY a dose/rate/duration copied exactly as written (e.g. "10 ml/kg/hr", "5-7 ml/kg over 1-2 hr").
  Never put a procedure name here. null if no dose is printed.
- step: integer order within a treatment sequence, else null
- evidence: verbatim snippet from the page (max 25 words)

Rules:
1. ONE entity per head/tail. Split "RL / NS", "crystalloid or colloid", "FFP / cryoprecipitate",
   "A & B" and comma lists ("pleural effusion, ascites", "malena, epistaxis, gum bleed") into separate triples.
2. Do NOT call severity classes or shock states "complications". Use HAS_SEVERITY_CLASS
   (e.g. without warning signs / with warning signs / severe) and HAS_SHOCK_STATE (e.g. compensated / hypotensive).
   The disease is always the HEAD.
3. Items in a "Warning signs" box use HAS_WARNING_SIGN.
4. Investigations: use DIAGNOSED_BY, one triple per test, condition = the tier written on the page
   ("essential" / "desirable" / "optional").
5. Escalation chains: one TREATED_WITH triple per step with its dose and `step`, and link consecutive
   steps with NEXT_STEP (condition = "no improvement after 1 hr", "improvement", etc.).
   Include every tapering step and the stop time.
6. "Look for X, Y, Z and treat accordingly" boxes: EVALUATE_FOR, one triple per item,
   condition = the branch that leads there.
7. General instructions (start oxygen, urgent referral to PICU, "keep a high threshold for invasive
   procedures") use ADVICE with the sentence as tail.
8. Expand abbreviations only when the page itself does (RL = ringer's lactate, NS = normal saline).
9. Copy numbers exactly as printed. Do not add medical knowledge that is not on the page.
10. Every section in "sections" must produce at least one triple.
11. Keep wording complete (e.g. "live in / travel to dengue endemic area"); do not shorten.
12. head/tail: lowercase, singular, no dose in the name. Return ONLY the JSON object.

PAGE TEXT:
"""

def normalise_response(raw):
    """Return {'meta','sections','triples'} or raise ValueError."""
    if isinstance(raw, list):                     # model ignored the wrapper
        raw = {"meta": {}, "sections": [], "triples": raw}
    if not isinstance(raw, dict) or not isinstance(raw.get("triples"), list) or not raw["triples"]:
        raise ValueError("response has no non-empty 'triples' list")
    raw.setdefault("meta", {})
    raw.setdefault("sections", [])
    return raw

def load_cache(path):
    """Return cached dict, or None if missing or in the old list format."""
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "triples" in data:
        return data
    print(f"  Old-format cache for {path.stem}, re-extracting")
    return None

def extract(name: str, retries: int = 4):
    cache = OUT / f"{name}.json"

    cached = load_cache(cache)
    if cached:
        print(f"  Using cached triples for {name}")
        return cached

    img = Image.open(PAGES / f"{name}.png")
    text = (PAGES / f"{name}.txt").read_text()

    for model_name in MODELS:
        print(f"\nTrying {model_name} for {name}")

        for attempt in range(retries):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[PROMPT + text, img],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                        max_output_tokens=32768,
                    ),
                )
                data = normalise_response(json.loads(resp.text))

                for t in data["triples"]:
                    t["source"] = f"{name}.pdf"
                    t["extracted_by"] = model_name
                data["extracted_by"] = model_name

                cache.write_text(json.dumps(data, indent=2, ensure_ascii=False))
                print(f"  Extracted {len(data['triples'])} triples, "
                      f"{len(data['sections'])} sections using {model_name}")
                return data

            except (json.JSONDecodeError, ValueError) as e:
                print(f"  Bad response from {model_name}: {e}")
                if attempt < retries - 1:
                    time.sleep(10)

            except Exception as e:
                msg = str(e)
                print(f"  API error: {msg[:250]}")

                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    if "PerDay" in msg or "per day" in msg.lower():
                        print(f"  Daily quota exceeded for {model_name}. Switching model...")
                        break
                    elif "PerMinute" in msg or "per minute" in msg.lower():
                        print("  Per-minute quota exceeded. Waiting 60 seconds...")
                        time.sleep(60)
                    else:
                        print("  Quota limit detected. Switching to next model...")
                        break
                elif "503" in msg or "UNAVAILABLE" in msg:
                    wait = min(15 * (2 ** attempt), 120)
                    wait += random.uniform(1, 5)

                    print(
                        f"  Gemini server overloaded (503). "
                        f"Retrying in {wait:.1f} seconds..."
                    )

                    time.sleep(wait)

                else:
                    print(f"  Unexpected API error: {msg[:250]}")
                    break

    raise RuntimeError(
        f"All Gemini models failed for {name}. Check API quotas and model availability."
    )

if __name__ == "__main__":
    for png in sorted(PAGES.glob("*.png")):
        name = png.stem
        data = extract(name)
        meta = data.get("meta") or {}
        print(f"\n=== {name}: {len(data['triples'])} triples | "
              f"{meta.get('title')} | ICD-10 {meta.get('icd10')} | {meta.get('version_date')} ===")
        for t in data["triples"][:8]:
            print(
                f"  {t['head']} -[{t['relation']}]-> {t['tail']}"
                + (f"  | if {t['condition']}" if t.get("condition") else "")
                + (f"  | {t['dosage']}" if t.get("dosage") else "")
            )
        time.sleep(4)