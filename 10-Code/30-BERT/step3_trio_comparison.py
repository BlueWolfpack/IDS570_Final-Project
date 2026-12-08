"""
BERT step 3: TF-IDF vs BERT side by side (tutorial Part VI, adapted)

No models are loaded: everything comes from the files steps 1 and 2 saved.

Inputs
    30-Outputs/20-Files/30-bert
        10_cue_nitrogen_sentences_labeled.json   cue labels for the 166 sentences
        11_test_set.json                         the 12 test sentences and their labels
        12_tfidf_test_similarity.json            12 x 12 TF-IDF similarity (step 1)
        21_bert_test_similarity.json             12 x 12 BERT similarity (step 2)
        14_tfidf_similarity_all.npy              166 x 166 TF-IDF similarity (step 1)
        23_bert_similarity_all.npy               166 x 166 BERT similarity (step 2)

Outputs
    30-Outputs/20-Files/30-bert
        30_pair_comparison.json / .md            test-set pairs: TF-IDF vs BERT
        31_label_separation.json / .md           within- vs between-label similarity, both methods
        32_method_agreement.json / .md           how closely BERT tracks TF-IDF over all pairs
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "30-Outputs" / "20-Files" / "30-bert"
OUT_DIR.mkdir(parents=True, exist_ok=True)
enc = "utf-8"

# ---------------------------------------------------------------------------
# Part 1: pair-by-pair comparison on the 12-sentence test set
# ---------------------------------------------------------------------------
test_df = pd.read_json(OUT_DIR / "11_test_set.json", encoding=enc)
labels = test_df["label"].tolist()
tfidf_test = pd.read_json(
    OUT_DIR / "12_tfidf_test_similarity.json", orient="index"
).to_numpy()
bert_test = pd.read_json(
    OUT_DIR / "21_bert_test_similarity.json", orient="index"
).to_numpy()

# maps label to row number
idx = {lab: i for i, lab in enumerate(labels)}  # find sentences by label, not position


def i(name):
    return idx[name]


# looks up label/rownumber
eco = [i("Ecological (text1.2)"), i("Ecological (text7.1)")]
mgmt = [i("Management (text41.6)"), i("Management (text72.8)")]
both = i("Both uses (text85.2)")
control = i("Control: earthworms (text83.8)")
others = [k for k in range(len(labels)) if k != control]


# averages the pairs it is given (covers both cases)
def avg(sim, pairs):
    return float(np.mean([sim[a, b] for a, b in pairs]))


# each entry is a name and a list of pairs
# A single pair compares two specific sentences
comparisons = [
    (
        'Notation A: "N" vs "nitrogen"',
        [(i("Notation A (abbreviated)"), i("Notation A (expanded)"))],
    ),
    (
        "Notation B: N, ECM, SOM",
        [(i("Notation B (abbreviated)"), i("Notation B (expanded)"))],
    ),
    ("Paraphrase pair", [(i("Paraphrase (text1.1)"), i("Paraphrase (text4.2)"))]),
    ("Ecological vs ecological", [(eco[0], eco[1])]),
    ("Management vs management", [(mgmt[0], mgmt[1])]),
    # builds 4 eco-manag pairs
    ("Ecological vs management (avg of 4)", [(a, b) for a in eco for b in mgmt]),
    ("Both uses vs ecological (avg of 2)", [(both, a) for a in eco]),
    ("Both uses vs management (avg of 2)", [(both, b) for b in mgmt]),
    ("Control vs all others (avg of 11)", [(control, k) for k in others]),
]

rows = []
for name, pairs in comparisons:
    t, b = avg(tfidf_test, pairs), avg(bert_test, pairs)
    rows.append(
        {
            "Comparison": name,
            "TF-IDF": round(t, 2),
            "BERT": round(b, 2),
            "BERT - TF-IDF": round(b - t, 2),
        }
    )
    # a pos diff means BERT sees the pair as more similar than TF-IDF does
pair_df = pd.DataFrame(rows)
print("Test-set pairs:\n")
print(pair_df.to_string(index=False))

pair_df.to_json(OUT_DIR / "30_pair_comparison.json", orient="records", indent=2)
with open(OUT_DIR / "30_pair_comparison.md", "w", encoding=enc) as f:
    f.write(pair_df.to_markdown(index=False))

# ---------------------------------------------------------------------------
# Part 2: do the cue labels separate? (all 166 sentences, both methods)
# ---------------------------------------------------------------------------

df = pd.read_json(OUT_DIR / "10_cue_nitrogen_sentences_labeled.json", encoding=enc)

# all cue labels in matrix order
labs = df["cue_label"].to_numpy()

tfidf_all = np.load(OUT_DIR / "14_tfidf_similarity_all.npy")
bert_all = np.load(OUT_DIR / "23_bert_similarity_all.npy")

# verify matrices are the same size
assert tfidf_all.shape == bert_all.shape == (len(df), len(df))

# every pair once, no self-pairs
# named bc it is the upper part of the symmetrical/diag matrix
upper = np.triu_indices(len(df), k=1)


def block_mean(sim, a, b):
    block = sim[np.ix_(labs == a, labs == b)]
    if a == b:
        block = block[np.triu_indices_from(block, k=1)]
    return float(block.mean())


sep_rows = []
for method, sim in [("TF-IDF", tfidf_all), ("BERT", bert_all)]:
    within_eco = block_mean(sim, "ecological", "ecological")
    within_mgmt = block_mean(sim, "management", "management")
    between = block_mean(sim, "ecological", "management")
    within = (within_eco + within_mgmt) / 2
    sd = float(sim[upper].std())
    sep_rows.append(
        {
            "Method": method,
            "Within ecological": round(within_eco, 3),
            "Within management": round(within_mgmt, 3),
            "Ecological vs management": round(between, 3),
            "Separation (within - between)": round(within - between, 3),
            "Separation in SDs": round((within - between) / sd, 2),
            "Mean of all pairs": round(float(sim[upper].mean()), 3),
        }
    )
sep_df = pd.DataFrame(sep_rows)
print("\nLabel separation:\n")
print(sep_df.to_string(index=False))

sep_df.to_json(OUT_DIR / "31_label_separation.json", orient="records", indent=2)
with open(OUT_DIR / "31_label_separation.md", "w", encoding=enc) as f:
    f.write(sep_df.to_markdown(index=False))

# ---------------------------------------------------------------------------
# Part 3: how closely does BERT track word overlap?
# ---------------------------------------------------------------------------
rho, p = spearmanr(tfidf_all[upper], bert_all[upper])
agree = pd.DataFrame(
    [
        {
            "Sentence pairs": len(upper[0]),
            "Spearman correlation (TF-IDF vs BERT)": round(float(rho), 3),
            "p-value": f"{p:.1e}",
        }
    ]
)
print("\nMethod agreement:\n")
print(agree.to_string(index=False))

agree.to_json(OUT_DIR / "32_method_agreement.json", orient="records", indent=2)
with open(OUT_DIR / "32_method_agreement.md", "w", encoding=enc) as f:
    f.write(agree.to_markdown(index=False))

print(f"\nSaved step 3 outputs to {OUT_DIR}")
