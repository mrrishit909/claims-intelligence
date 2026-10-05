"""estimate-engine, policy-engine and document-parser. Deterministic: catalogue look-ups, coverage arithmetic and regexes.

The parts and labour catalogue is a mock with round, invented prices. The point is the join (finding -> operation -> parts,
labour, paint by vehicle class and region), not the dollar values.
"""
import re

VERSION = "estimate-rules-1.0.0"
PART_PRICE = {"bumper": {"sedan": 420, "suv": 540, "truck": 610, "luxury": 1150}, "fender": {"sedan": 310, "suv": 380, "truck": 430, "luxury": 890},
              "door": {"sedan": 640, "suv": 760, "truck": 820, "luxury": 1700}, "hood": {"sedan": 520, "suv": 640, "truck": 700, "luxury": 1500},
              "headlight": {"sedan": 260, "suv": 320, "truck": 340, "luxury": 1250}}
HOURS = {"bumper": (2.0, 2.5, 2.5), "fender": (3.0, 3.5, 3.0), "door": (4.0, 4.5, 3.5), "hood": (3.5, 3.0, 3.5), "headlight": (0.5, 0.8, 0.0)}      # repair, replace, paint
RATE = {"northeast": (68, 72), "southeast": (54, 58), "midwest": (52, 56), "west": (72, 76)}                                                  # body, paint $/hour
IGNORE_BELOW, REPLACE_ABOVE = 0.02, 0.20
ADJUSTER_ABOVE = 5000.0


def _line(part, op, vehicle, region, scale=1.0):
    repair_h, replace_h, paint_h = HOURS[part]
    body, paint = RATE[region]
    labour = (replace_h if op == "replace" else repair_h * scale) * body
    return {"part": part, "operation": op, "parts_cost": PART_PRICE[part][vehicle] if op == "replace" else 0, "labour_cost": round(labour, 2), "paint_cost": round(paint_h * paint, 2)}


def build(findings, vehicle, region):
    """findings: [{object_class, severity, confidence}] already merged per part -> line items with a low and a high total.
    The range comes from two things: how sure the vision model is, and whether a part near the replace threshold is repaired or replaced."""
    items, low, high = [], 0.0, 0.0
    for f in findings:
        part, s, c = f["object_class"], f["severity"], f["confidence"]
        if s < IGNORE_BELOW:
            continue
        spread = 0.10 + 0.5 * (1 - c)
        if s >= REPLACE_ABOVE * 1.25:
            lo = hi = _line(part, "replace", vehicle, region)
        elif s >= REPLACE_ABOVE * 0.75:                       # borderline: repair is the low case, replacement the high case
            lo, hi = _line(part, "repair", vehicle, region, 2.0), _line(part, "replace", vehicle, region)
        else:
            lo = hi = _line(part, "repair", vehicle, region, 0.5 + 1.5 * s / REPLACE_ABOVE)
        cost = lambda x: x["parts_cost"] + x["labour_cost"] + x["paint_cost"]      # noqa: E731
        item_lo, item_hi = cost(lo) * (1 - spread), cost(hi) * (1 + spread)
        items.append({"part": part, "severity": s, "confidence": c, "operation": lo["operation"] if lo is hi else f"{lo['operation']} or {hi['operation']}",
                      "low": round(item_lo, 2), "high": round(item_hi, 2), "detail": {"low": lo, "high": hi}})
        low, high = low + item_lo, high + item_hi
    return {"line_items": items, "total_low": round(low, 2), "total_high": round(high, 2), "engine": VERSION}


def coverage(policy, loss_type, loss_date, est):
    """policy-engine: is the loss covered, and what is payable after the deductible."""
    issues = []
    if not (policy["effective_from"] <= loss_date <= policy["effective_to"]):
        issues.append("loss date is outside the policy period")
    need = {"collision": "collision", "comprehensive": "comprehensive", "glass": "comprehensive", "theft": "comprehensive"}.get(loss_type)
    if need and not policy["coverage_json"].get(need):
        issues.append(f"policy has no {need} cover")
    ded = float(policy["deductible"])
    return {"covered": not issues, "issues": issues, "deductible": ded, "payable_low": round(max(0.0, est["total_low"] - ded), 2) if not issues else 0.0,
            "payable_high": round(max(0.0, est["total_high"] - ded), 2) if not issues else 0.0}


FIELDS = {"report_number": r"report\s*(?:no|number|#)[.:]?\s*([A-Z]{2}-\d{4}-\d{3,6})", "incident_date": r"date of incident[.:]?\s*(\d{4}-\d{2}-\d{2})",
          "location": r"location[.:]?\s*([^\n]+)", "vehicles_involved": r"vehicles involved[.:]?\s*(\d+)", "injuries_reported": r"injuries reported[.:]?\s*(yes|no)",
          "witnesses": r"witnesses[.:]?\s*(\d+|none)"}


def parse_report(text):
    """document-parser for typed police reports: labelled fields by regex. Scanned documents (OCR) are not handled in this build."""
    out = {}
    for key, pat in FIELDS.items():
        m = re.search(pat, text, re.I)
        out[key] = m.group(1).strip() if m else None
    out["vehicles_involved"] = int(out["vehicles_involved"]) if out["vehicles_involved"] else None
    out["injuries_reported"] = None if out["injuries_reported"] is None else out["injuries_reported"].lower() == "yes"
    out["fields_found"] = sum(v is not None for v in out.values())
    return out


def report_mismatches(extracted, loss_date, injury_claimed):
    out = []
    if extracted.get("incident_date") and extracted["incident_date"] != loss_date.isoformat():
        out.append(f"police report gives the incident date as {extracted['incident_date']}, the claim says {loss_date.isoformat()}")
    if extracted.get("injuries_reported") is False and injury_claimed:
        out.append("police report records no injuries, the claim includes an injury")
    return out
