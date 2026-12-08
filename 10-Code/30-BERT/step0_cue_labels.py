"""
BERT step 0

INPUTS
    00-Data
        cue_lists.json                  dictionary of cue words

    30-Outputs/20-Files/
        nitrogen_sentences_places.json  sentences with spaCy labeled places

OUTPUTS
    30-Outputs/20-Files/30-bert
        10_cue_nitrogen_sentences_labeled.json  cue labeled sentences
"""

import json, re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_PATH = PROJECT_ROOT / "30-Outputs" / "20-Files" / "nitrogen_sentences_places.json"
CUE_PATH = PROJECT_ROOT / "00-Data" / "cue_lists.json"
OUT_PATH = (
    PROJECT_ROOT
    / "30-Outputs"
    / "20-Files"
    / "30-bert"
    / "10_cue_nitrogen_sentences_labeled.json"
)

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

enc = "utf-8"

with open(CUE_PATH, encoding=enc) as f:
    cues = json.load(f)


def glob_to_regex(patterns):
    parts = []
    for p in patterns:
        rx = re.escape(p).replace(r"\*", r"\w*").replace(r"\ ", r"\s+")
        parts.append(r"\b" + rx + ("" if p.endswith("*") else r"\b"))
    return re.compile("|".join(parts), re.IGNORECASE)


ECO_RX = glob_to_regex(cues["ecological"])
MGMT_RX = glob_to_regex(cues["management"] + cues["management_phrases"])


def cue_label(text):
    eco, mgmt = bool(ECO_RX.search(text)), bool(MGMT_RX.search(text))
    if eco and mgmt:
        return "mixed"
    return "ecological" if eco else "management" if mgmt else "none"


with open(IN_PATH, encoding=enc) as f:
    sentences = json.load(f)

for s in sentences:
    s["cue_label"] = cue_label(s["sentence"])

with open(OUT_PATH, "w", encoding=enc) as f:
    json.dump(sentences, f, ensure_ascii=False, indent=2)

from collections import Counter

print(Counter(s["cue_label"] for s in sentences))  # expect 67 / 35 / 31 / 33
print(f"saved {OUT_PATH}")
