"""
Step 2: Named Entity Recognition (spaCy)

Inputs
  - 30-Outputs/20-Files/10-TF-IDF/nitrogen_sentences.json   one record per sentence containing "nitrogen"
                              (sent_id, doc_id, title, sentence), written by the R script
  - 00-Data/n_labeled_abstracts.json  full corpus; first record is the notes object

Outputs (30-Outputs/20-Files/), replaced on every run
  - nitrogen_entities_raw.json       every entity found in the nitrogen sentences
  - nitrogen_entity_counts.json      entity frequency by label, nitrogen sentences
  - corpus_label_counts.json         entity counts by label, full abstracts
  - corpus_entity_counts.json        entity frequency by label, full abstracts
  - nitrogen_place_counts_raw.json   GPE/LOC per abstract, before review
  - nitrogen_place_counts.json       real places only
  - nitrogen_country_counts.json     places grouped by country/region
  - nitrogen_place_mislabels.json    GPE/LOC entities that are not places
  - nitrogen_place_examples.json     example sentences per country
  - nitrogen_sentences_places.json   nitrogen sentences with study places attached
"""

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import spacy

# ---------------------------------------------------------------------------
# 1. Paths (adjust the two input paths if the files live in another folder)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # IDS570_Final-Project
SENT_PATH = PROJECT_ROOT / "30-Outputs" / "20-Files" / "10-TF-IDF" / "nitrogen_sentences.json"
ABS_PATH = PROJECT_ROOT / "00-Data" / "n_labeled_abstracts.json"
OUT_DIR = PROJECT_ROOT / "30-Outputs" / "20-Files"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clear this script's old outputs so stale copies can't linger
OUTPUTS = [
    "nitrogen_entities_raw.json",
    "nitrogen_entity_counts.json",
    "corpus_label_counts.json",
    "corpus_entity_counts.json",
    "nitrogen_place_counts_raw.json",
    "nitrogen_place_counts.json",
    "nitrogen_country_counts.json",
    "nitrogen_place_mislabels.json",
    "nitrogen_place_examples.json",
    "nitrogen_sentences_places.json",
]
for name in OUTPUTS:
    (OUT_DIR / name).unlink(missing_ok=True)


def save_json(obj, name):
    """Write obj to OUT_DIR/name, overwriting any existing file."""
    path = OUT_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"[{datetime.now():%H:%M:%S}] saved {path}")


def normalize_ent(text):
    """Collapse whitespace and trim punctuation at the edges of an entity."""
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(".,;:()[]\"'")


# ---------------------------------------------------------------------------
# 2. Places: accepted places -> country/region, and reviewed non-places
# ---------------------------------------------------------------------------
PLACES = {
    "Japan": "Japan",
    "Hokkaido": "Japan",
    "Sapporo": "Japan",
    "the Shibetsu River": "Japan",
    "China": "China",
    "Netherlands": "Netherlands",
    "Ossekampen": "Netherlands",
    "Zambia": "Zambia",
    "Kabwe": "Zambia",
    "Kenya": "Kenya",
    "Africa": "Africa (region)",
    "U.S.": "USA",
    "Ohio": "USA",
    "North America": "North America (region)",
    "Arctic": "Arctic (region)",
}

NOT_PLACES = {
    "Proteobacteria": "bacterial taxon",
    "Verrucomicrobia": "bacterial taxon",
    "Acidobacteria": "bacterial taxon",
    "Actinobacteria": "bacterial taxon",
    "Flavobacteria": "bacterial taxon",
    "Gammaproteobacteria": "bacterial taxon",
    "Actinosynnemataceae": "bacterial taxon",
    "SAR202": "bacterial taxon",
    "Bradyrhizobium": "bacterial taxon",
    "Thaumarchaeota": "archaeal taxon",
    "Mucoromycotina": "fungal taxon",
    "Tamarix spp.": "plant taxon",
    "Tamarix spp": "plant taxon",
    "Oryza": "plant taxon",
    "japonica": "plant taxon",
    "nirK": "gene",
    "nosZ+": "gene",
    "nosZ": "gene",
    "Pb": "chemical",
    "ZnO": "chemical",
    "Ammonia": "chemical",
    "Fluvisol": "soil type",
    "Karst": "soil/landform type",
    "Truog": "method",
    "NS": "gene cluster label",
}

# ---------------------------------------------------------------------------
# 3. Load model and data
# ---------------------------------------------------------------------------
nlp = spacy.load("en_core_web_sm")
print("spaCy model loaded.")

with open(SENT_PATH, "r", encoding="utf-8") as f:
    sentences = json.load(f)
print(f"Number of sentences w/ nitrogen: {len(sentences)}")

with open(ABS_PATH, "r", encoding="utf-8") as f:
    abstracts = json.load(f)[1:]  # [1:] drops the notes object
print(f"Number of abstracts: {len(abstracts)}")

# Abstract IDs match quanteda's docnames: text1 = first abstract after the notes object
abstract_ids = {f"text{i + 1}": rec for i, rec in enumerate(abstracts)}

# Sanity check: every sentence's doc_id points to the abstract with the same title
mismatches = [
    s["sent_id"]
    for s in sentences
    if abstract_ids.get(s["doc_id"], {}).get("title") != s.get("title")
]
if mismatches:
    raise ValueError(
        f"{len(mismatches)} sentences don't match their abstract's title, "
        f"e.g. {mismatches[:3]}. Check that both files are the same version."
    )

# ---------------------------------------------------------------------------
# 4. NER on the nitrogen sentences
# ---------------------------------------------------------------------------
all_entities = []
for s in sentences:
    doc = nlp(s["sentence"])
    for ent in doc.ents:
        all_entities.append(
            {
                "sent_id": s["sent_id"],
                "doc_id": s["doc_id"],
                "entity": normalize_ent(ent.text),
                "entity_label": ent.label_,
                "entity_sent": s["sentence"],
            }
        )
print(f"Total entities extracted from nitrogen sentences: {len(all_entities)}")
save_json(all_entities, "nitrogen_entities_raw.json")

counts_by_label = defaultdict(Counter)
for e in all_entities:
    counts_by_label[e["entity_label"]][e["entity"]] += 1
save_json(
    {lab: dict(c.most_common()) for lab, c in sorted(counts_by_label.items())},
    "nitrogen_entity_counts.json",
)

# ---------------------------------------------------------------------------
# 5. NER on the full abstracts (corpus-wide frequency table + places per abstract)
# ---------------------------------------------------------------------------
corpus_label_counts = Counter()
corpus_counts_by_label = defaultdict(Counter)
abstract_places = defaultdict(set)

for doc_id, rec in abstract_ids.items():
    doc = nlp(rec.get("abstract", ""))
    for ent in doc.ents:
        text = normalize_ent(ent.text)
        corpus_label_counts[ent.label_] += 1
        corpus_counts_by_label[ent.label_][text] += 1
        if ent.label_ in ("GPE", "LOC"):
            abstract_places[doc_id].add(text)

save_json(dict(corpus_label_counts.most_common()), "corpus_label_counts.json")
save_json(
    {lab: dict(c.most_common()) for lab, c in sorted(corpus_counts_by_label.items())},
    "corpus_entity_counts.json",
)

# ---------------------------------------------------------------------------
# 6. Attach study places to each nitrogen sentence and count them
# ---------------------------------------------------------------------------
for s in sentences:
    s["study_places_raw"] = sorted(abstract_places.get(s["doc_id"], []))

# Counts = number of nitrogen sentences whose abstract mentions the place
raw_counts = Counter(p for s in sentences for p in s["study_places_raw"])
save_json(dict(raw_counts.most_common()), "nitrogen_place_counts_raw.json")

place_counts = Counter({p: n for p, n in raw_counts.items() if p in PLACES})
save_json(dict(place_counts.most_common()), "nitrogen_place_counts.json")

excluded = {
    p: {"count": n, "actually": NOT_PLACES.get(p, "unreviewed")}
    for p, n in raw_counts.most_common()
    if p not in PLACES
}
save_json(excluded, "nitrogen_place_mislabels.json")

unreviewed = [p for p, v in excluded.items() if v["actually"] == "unreviewed"]
if unreviewed:
    print(f"Review these and add them to PLACES or NOT_PLACES: {unreviewed}")

for s in sentences:
    s["study_places"] = sorted(p for p in s["study_places_raw"] if p in PLACES)
    s["study_countries"] = sorted({PLACES[p] for p in s["study_places"]})
    del s["study_places_raw"]

# Each sentence counted once per country (no double counting Japan + Hokkaido)
country_counts = Counter(c for s in sentences for c in s["study_countries"])
save_json(dict(country_counts.most_common()), "nitrogen_country_counts.json")

# ---------------------------------------------------------------------------
# 7. Co-occurrence examples (up to 3 sentences per country) and final export
# ---------------------------------------------------------------------------
examples = defaultdict(list)
for s in sentences:
    for c in s["study_countries"]:
        if len(examples[c]) < 3:
            examples[c].append(
                {
                    "sent_id": s["sent_id"],
                    "title": s["title"],
                    "sentence": s["sentence"],
                }
            )
save_json(dict(examples), "nitrogen_place_examples.json")

save_json(sentences, "nitrogen_sentences_places.json")

print(f"\n{len(place_counts)} real places, {len(excluded)} excluded GPE/LOC entities")
print("Sentences per country:", country_counts.most_common())
print("Entity labels in full abstracts:", corpus_label_counts.most_common())
