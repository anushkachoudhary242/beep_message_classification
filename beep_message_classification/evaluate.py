"""
Check the model's labels two ways:
1. Accuracy against my hand labels (data/reference_template_labels.csv), matched by normalized template.
2. Consistency: copies of the same template (differing only in "Urgent!!", "pls", etc.) should get the same intent.

Usage: python evaluate.py [output/intents_all.csv]
"""
import csv
import sys
from collections import defaultdict, Counter
from pathlib import Path

from normalize import normalize

ROOT = Path(__file__).parent
path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "output" / "intents_all.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8")))
ref = {r["template"]: r for r in csv.DictReader(open(ROOT / "data" / "reference_template_labels.csv", encoding="utf-8"))}

correct, wrong, unknown = 0, [], []
by_template = defaultdict(list)
for r in rows:
    t = normalize(r["message"])
    by_template[t].append(r)
    if t not in ref:
        unknown.append(r)
    elif ref[t]["intent"] == r["intent"]:
        correct += 1
    else:
        wrong.append((r, ref[t]))

scored = correct + len(wrong)
print(f"Agreement with hand labels: {correct}/{scored} = {correct / max(1, scored):.1%}")
if unknown:
    print(f"{len(unknown)} messages have no hand label (new templates)")
if wrong:
    print("\nDisagreements (model -> hand label):")
    for r, ref_row in wrong:
        note = f"  [{ref_row['note']}]" if ref_row["note"] else ""
        print(f"  {r['message_id']}: {r['intent']} -> {ref_row['intent']} | {r['message']}{note}")

inconsistent = {t: Counter(x["intent"] for x in rs) for t, rs in by_template.items()
                if len({x["intent"] for x in rs}) > 1}
print(f"\nTemplates: {len(by_template)} | inconsistent across copies: {len(inconsistent)}")
for t, c in inconsistent.items():
    print(f"  '{t}': {dict(c)}")
