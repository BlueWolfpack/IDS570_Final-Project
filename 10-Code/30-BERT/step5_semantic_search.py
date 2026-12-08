"""
BERT step 5: semantic search over the nitrogen sentences (tutorial Part VIII)

Each query describes one use of "nitrogen". The model finds the most similar
sentences, and we check those hits against the cue labels: do the hits carry the
label we'd expect, and does the search find relevant sentences with no cue words?

Inputs
    30-Outputs/20-Files/30-bert
        10_cue_nitrogen_sentences_labeled.json   sentences, cue labels, study countries
        20_bert_embeddings_all.npy               166 x 384 embeddings from step 2

Outputs
    30-Outputs/20-Files/30-bert
        50_search_results.json / .md             top hits for every query
        51_search_summary.json / .md             per query: how many hits match the expected label
        52_search_uncued_hits.md                 hits with no cue words (for close reading)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "30-Outputs" / "20-Files" / "30-bert"
DATA_DIR.mkdir(parents=True, exist_ok=True)
enc = "utf-8"
TOP_K = 10

# ---------------------------------------------------------------------------
# Queries: (name, query text, the cue label we'd expect the hits to have)
# ---------------------------------------------------------------------------
QUERIES = [
    (
        "Plant nutrient",
        "nitrogen available to plants for uptake and growth",
        "ecological",
    ),
    ("Microbial cycling", "soil microbes transform and cycle nitrogen", "ecological"),
    (
        "Loss to environment",
        "nitrogen lost from soil to the atmosphere or groundwater",
        "management",
    ),
    (
        "Fertilizer input",
        "fertilizer nitrogen applied to agricultural crops",
        "management",
    ),
    (
        "Measured property",
        "soil nitrogen content measured alongside carbon and pH",
        None,
    ),
]

# ---------------------------------------------------------------------------
# Load the corpus and its embeddings (row i of the embeddings = row i of df)
# ---------------------------------------------------------------------------
df = pd.read_json(DATA_DIR / "10_cue_nitrogen_sentences_labeled.json", encoding=enc)
embeddings = np.load(DATA_DIR / "20_bert_embeddings_all.npy")
assert len(df) == embeddings.shape[0]

# Same model as step 2, so queries land in the same vector space as the sentences
model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# Search: embed each query, score it against every sentence, keep the top K
# ---------------------------------------------------------------------------
results = []
for name, query, expected in QUERIES:
    query_embedding = model.encode([query])  # shape (1, 384)
    scores = cosine_similarity(query_embedding, embeddings)[0]  # shape (166,)
    top = np.argsort(scores)[::-1][:TOP_K]  # row numbers, best first

    print(f'\nQuery: "{query}"  (expected: {expected or "no expectation"})')
    print("-" * 90)
    for rank, row in enumerate(top, start=1):
        s = df.iloc[row]
        print(
            f"  {rank:>2}. [{scores[row]:.3f}] {s['cue_label']:<10} {s['sent_id']:<9} {s['sentence'][:80]}"
        )
        results.append(
            {
                "query_name": name,
                "query": query,
                "expected_label": expected,
                "rank": rank,
                "score": round(float(scores[row]), 3),
                "sent_id": s["sent_id"],
                "cue_label": s["cue_label"],
                "study_countries": ", ".join(s["study_countries"]) or "none named",
                "sentence": s["sentence"],
            }
        )

res_df = pd.DataFrame(results)
res_df.to_json(
    DATA_DIR / "50_search_results.json", orient="records", force_ascii=False, indent=2
)

# Markdown version: shorten sentences so the table stays readable
md_df = res_df[
    ["query_name", "rank", "score", "cue_label", "sent_id", "sentence"]
].copy()
md_df["sentence"] = [
    (t[:150] + "…" if len(t) > 150 else t).replace("|", "\\|")
    for t in md_df["sentence"]
]
with open(DATA_DIR / "50_search_results.md", "w", encoding=enc) as f:
    f.write(md_df.to_markdown(index=False))

# ---------------------------------------------------------------------------
# Summary: how many of each query's hits carry the expected label?
# ---------------------------------------------------------------------------
summary_rows = []
for name, query, expected in QUERIES:
    hits = res_df[res_df["query_name"] == name]
    counts = hits["cue_label"].value_counts()
    summary_rows.append(
        {
            "Query": name,
            "Expected label": expected or "n/a",
            f"Hits with expected label (of {TOP_K})": (
                int(counts.get(expected, 0)) if expected else "n/a"
            ),
            "ecological": int(counts.get("ecological", 0)),
            "management": int(counts.get("management", 0)),
            "mixed": int(counts.get("mixed", 0)),
            "none (no cue words)": int(counts.get("none", 0)),
            "Top score": hits["score"].max(),
            f"Score at rank {TOP_K}": hits["score"].min(),
        }
    )
summary = pd.DataFrame(summary_rows)
print("\nSummary:\n")
print(summary.to_string(index=False))

summary.to_json(DATA_DIR / "51_search_summary.json", orient="records", indent=2)
with open(DATA_DIR / "51_search_summary.md", "w", encoding=enc) as f:
    f.write(summary.to_markdown(index=False))

# ---------------------------------------------------------------------------
# Hits the keyword labels missed: relevant by meaning, but no cue words
# ---------------------------------------------------------------------------
uncued = res_df[res_df["cue_label"] == "none"][
    ["query_name", "rank", "score", "sent_id", "sentence"]
]
with open(DATA_DIR / "52_search_uncued_hits.md", "w", encoding=enc) as f:
    f.write(uncued.to_markdown(index=False) if len(uncued) else "_No uncued hits._")

print(f"\n{len(uncued)} hits had no cue words. Saved step 5 outputs to {DATA_DIR}")
