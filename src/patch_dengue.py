import json, pathlib

P = pathlib.Path("data/triples/paediatrics_dengue_fever.json")
d = json.loads(P.read_text())
T = d["triples"]
SRC = "paediatrics_dengue_fever.pdf"

if any(t.get("extracted_by") == "manual-correction" for t in T):
    raise SystemExit("already patched")

def mk(section, head, head_t, rel, tail, tail_t, cond=None, dose=None, step=None, ev=""):
    return {"section": section, "head": head, "head_type": head_t, "relation": rel,
            "tail": tail, "tail_type": tail_t, "condition": cond, "dosage": dose,
            "step": step, "evidence": ev, "source": SRC, "extracted_by": "manual-correction"}

# 1. drop the unconditional PRBC edge created from the section heading
T = [t for t in T if not t["section"].startswith("INDICATION FOR")]

# 2. severe dengue criteria are not "warning signs"
for t in T:
    if t["section"] == "SEVERE DENGUE":
        t.update(head="severe dengue", head_type="SeverityClass",
                 relation="HAS_CRITERION", condition=None)

# 3. symptom rule, shock-state criteria, discharge rule
for t in T:
    if t["section"] == "SYMPTOMS" and t["tail"] != "fever":
        t["condition"] = "fever and two of the following criteria"
    if t["relation"] == "HAS_SHOCK_STATE" and t["tail"] == "compensated shock":
        t["condition"] = "tachypnea, tachycardia, normotensive"
    if t["relation"] == "HAS_SHOCK_STATE" and t["tail"] == "hypotensive shock":
        t["condition"] = "tachypnea, tachycardia, hypotension, peripheral pulses not palpable"
    if t["relation"] == "DISCHARGE_IF":
        t["condition"] = "all of the following conditions must be present"

# 4. taper schedule belongs to hypotensive shock, on IV fluids
for t in T:
    if t["section"] == "HYPOTENSIVE SHOCK" and t["tail"] == "fluid":
        t.update(head="hypotensive shock", head_type="SeverityClass",
                 tail="intravenous fluids",
                 condition="improvement: gradually decrease infusion rate")

# 5. split merged referral tails
SPLIT = {
    "cold extremities, restlessness": (["cold extremities", "restlessness"], None),
    "bleeding and hemoconcentration": (["bleeding", "hemoconcentration"], None),
    "rising pcv & thrombocytopenia without clinical symptoms":
        (["rising pcv", "thrombocytopenia"], "without clinical symptoms"),
}
out = []
for t in T:
    if t["section"] == "REASONS FOR REFERRAL" and t["tail"] in SPLIT:
        tails, cond = SPLIT[t["tail"]]
        for x in tails:
            out.append({**t, "tail": x, "condition": cond or t.get("condition")})
    else:
        out.append(t)
T = out

# 6. missing items
TB = "TREATMENT OF PROBABLE DENGUE WITHOUT WARNING SIGNS"
T += [
 mk(TB, "dengue without warning signs", "SeverityClass", "ADVICE",
    "symptomatic ambulatory treatment", "Advice", ev="Symptomatic ambulatory treatment"),
 *[mk(TB, "dengue without warning signs", "SeverityClass", "MONITORED_BY", x, "Investigation",
      cond="daily", ev="Daily monitoring: clinical, PCV, platelets")
   for x in ("clinical status", "pcv", "platelet count")],
 mk("SHOCK", "dengue fever", "Condition", "ADVICE",
    "start bolus and arrange urgent referral with continuous monitoring by a health professional to facilities with a PICU",
    "Advice", cond="shock",
    ev="In case of shock, start bolus and arrange for urgent referral with continuous monitoring by a health professional to facilities with a PICU."),
 mk("HYPOTENSIVE SHOCK", "hypotensive shock", "SeverityClass", "TREATED_WITH",
    "intravenous fluids", "Fluid", cond="improvement: gradually decrease infusion rate",
    dose="stop at 48 hours", step=5, ev="Stop at 48 hours"),
 mk("COMPENSATED SHOCK", "compensated shock", "SeverityClass", "TREATED_WITH",
    "intravenous fluids", "Fluid", cond="further improvement",
    dose="continue till stable for 24 hours", step=4, ev="Continue IV fluids till stable for 24 hours"),
 mk("COMPENSATED SHOCK", "compensated shock", "SeverityClass", "ADVICE",
    "once stable, observe for 24 hours, then discharge if the discharge criteria is fulfilled",
    "Advice", cond="stable",
    ev="Once stable, observe for 24 hours, then discharge if the discharge criteria is fulfilled"),
]

d["triples"] = T
P.write_text(json.dumps(d, indent=2, ensure_ascii=False))
print(f"patched: {len(T)} triples")