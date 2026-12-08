"""Strip greeting/urgency noise so duplicate messages collapse to one template (used for consistency checks)."""
import re

PREFIXES = [r"urgent!!", r"pls reply", r"please help\.", r"hello sir,", r"hi,", r"hello sir", r"hi", r"sir", r"bhai"]
SUFFIXES = [r"asap", r"thanks", r"pls", r"!!", r"\?"]

def normalize(text: str) -> str:
    t = text.strip().lower()
    changed = True
    while changed:
        changed = False
        for p in PREFIXES:
            m = re.match(rf"^{p}\s+", t)
            if m:
                t = t[m.end():]; changed = True
        for s in SUFFIXES:
            m = re.search(rf"\s*{s}$", t)
            if m and m.start() > 0:
                t = t[:m.start()].rstrip(); changed = True
    return t.rstrip(" ?!.")
