import json, re, pathlib

d = json.loads(pathlib.Path("data/triples/paediatrics_dengue_fever.json").read_text())

def flat(t):
    s = " ".join(str(t.get(k) or "") for k in ("head", "tail", "condition", "dosage", "evidence"))
    return re.sub(r"[\s,.'’]", "", s.lower())

rows = [flat(t) for t in d["triples"]]
L = r"(?<![\d-])"   # number must not be the tail of a range

# every regex must match within ONE triple
SINGLE = {
 "oxygen/ABC step":            [r"oxygen"],
 "compensated: RL 10/kg/hr":   [r"ringer|rl", L + r"10ml/kg/hr"],
 "compensated: NS 10/kg/hr":   [r"saline", L + r"10ml/kg/hr"],
 "RL 10-15 (no improvement)":  [r"10-15ml/kg/hr"],
 "RL 15 (2nd hour)":           [L + r"15ml/kg/hr"],
 "colloid 10/kg/hr (3rd hr)":  [r"colloid", L + r"10ml/kg/hr"],
 "RL 5-7 ml/kg over 1-2 hr":   [r"5-7ml/kg"],
 "RL 3-5 ml/kg/hr":            [r"3-5ml/kg"],
 "hypotensive: crystalloid 20": [r"crystalloid", L + r"20ml/kg"],
 "hypotensive: colloid 20":    [r"colloid", L + r"20ml/kg"],
 "colloid 10-20 (PCV up)":     [r"colloid", r"10-20ml/kg"],
 "blood transfusion (PCV down)": [r"transfusion"],
 "taper 10 ml/kg/hr 1-2 hr":   [L + r"10ml/kg/hr", r"1-2hr"],
 "taper 7 ml/kg 2-3 hrs":      [L + r"7ml/kg", r"2-3hr"],
 "taper 5 ml/kg 2-4 hrs":      [L + r"5ml/kg", r"2-4hr"],
 "taper 3 ml/kg 2-4 hrs":      [L + r"3ml/kg", r"2-4hr"],
 "stop at 48 hours":           [r"stop", r"48"],
 "platelets: prolonged shock": [r"platelet", r"prolongedshock"],
 "platelets: PLT<10,000":      [r"platelet", r"10000"],
 "platelets: massive bleeding": [r"platelet", r"massivebleeding"],
 "PRBC: blood loss 10%":       [r"redcell|prbc", r"10%"],
 "PRBC: refractory shock":     [r"redcell|prbc", r"refractoryshock"],
 "PRBC: fluid overload":       [r"redcell|prbc", r"fluidoverload"],
 "FFP":                        [r"freshfrozenplasma|ffp"],
 "cryoprecipitate":            [r"cryoprecipitate"],
}
# each regex must appear in at least one triple
PRESENT = {
 "Hb": r"hb|hemoglobin|haemoglobin", "TLC": r"tlc", "DLC": r"dlc",
 "chest x-ray": r"chestx", "LFT": r"lft", "RFT": r"rft", "CPK": r"cpk", "albumin": r"albumin",
 "USG abdomen": r"usgabdomen", "dengue IgM": r"igm", "echocardiography": r"echocardiography",
 "PCR": r"pcr", "CVP monitoring": r"cvpmonitoring", "IVC collapsibility": r"ivc|collapsib",
 "pleural effusion": r"pleuraleffusion", "ascites": r"ascites", "malena": r"malena",
 "epistaxis": r"epistaxis", "gum bleed": r"gumbleed", "pulse pressure <20": r"pulsepressure",
 "cold clammy skin": r"clammy", "bleeding & hemoconcentration": r"hemoconcentration|haemoconcentration",
 "class: without warning signs": r"withoutwarningsign", "class: with warning signs": r"withwarningsign",
 "discharge: no fever 48h": r"48h", "discharge: platelet trend": r"trend",
 "discharge: stable haematocrit": r"haematocrit|hematocrit", "PICU referral": r"picu",
 "invasive procedures": r"invasive",
}

fails = []
for name, regs in SINGLE.items():
    if not any(all(re.search(r, row) for r in regs) for row in rows):
        fails.append(name)
for name, reg in PRESENT.items():
    if not any(re.search(reg, row) for row in rows):
        fails.append(name)

total = len(SINGLE) + len(PRESENT)
print(f"{total - len(fails)}/{total} gold checks passed")
for f in fails:
    print("  MISSING:", f)