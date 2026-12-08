"""
BERT step 1: corpus and TF-IDF baseline (tutorial Parts III-IV)

Inputs
    30-Outputs/20-Files/30-bert
        10_cue_nitrogen_sentences_labeled.json  one record per sentence containing "nitrogen"
                                                (sent_id, doc_id, title, sentence, _row, study_places, study_countries, cue_label)

Outputs
    30-Outputs/20-Files/30-bert
        11_test_set.json                         the 12 test sentences (shared with steps 2-3)
        12_tfidf_test_similarity.json / .md      12 x 12 TF-IDF cosine similarity, labeled
        13_tfidf_label_similarity.json / .md     average similarity within/between cue labels (166 sentences)
        14_tfidf_similarity_all.npy              166 x 166 TF-IDF similarity (rows in file order)
"""

# Main corpus: the 166 nitrogen sentences, using each sentence's cue label in place of the tutorial's labels.
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import numpy as np
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CNSL_PATH = (
    PROJECT_ROOT
    / "30-Outputs"
    / "20-Files"
    / "30-bert"
    / "10_cue_nitrogen_sentences_labeled.json"
)
OUT_DIR = PROJECT_ROOT / "30-Outputs" / "20-Files" / "30-bert"
OUT_DIR.mkdir(parents=True, exist_ok=True)

enc = "utf-8"
df = pd.read_json(CNSL_PATH, encoding=enc)

assert df["sent_id"].is_unique
corpus_text = df.set_index("sent_id")["sentence"]

# original text (prior to Claude expanding abbreviations)
abbreviated = {
    "text7.9": "Our results show that, without large differences in root mycorrhizal community, the N uptake patterns of understory trees vary between beneath different overstory trees.",
    "text2.2": "Through their access to organic N, ectomycorrhizal (ECM) fungi compete with free-living soil microbes; this competition is thought to slow down SOM decomposition.",
}


test_set = [
    # (source, sent_id, label)
    ("abbreviated", "text7.9", "Notation A (abbreviated)"),
    ("corpus", "text7.9", "Notation A (expanded)"),
    ("abbreviated", "text2.2", "Notation B (abbreviated)"),
    ("corpus", "text2.2", "Notation B (expanded)"),
    ("corpus", "text1.1", "Paraphrase (text1.1)"),
    ("corpus", "text4.2", "Paraphrase (text4.2)"),
    ("corpus", "text1.2", "Ecological (text1.2)"),
    ("corpus", "text7.1", "Ecological (text7.1)"),
    ("corpus", "text41.6", "Management (text41.6)"),
    ("corpus", "text72.8", "Management (text72.8)"),
    ("corpus", "text85.2", "Both uses (text85.2)"),
    ("corpus", "text83.8", "Control: earthworms (text83.8)"),
]

# A small test set, the equivalent of the Virginia Company trio
test_df = pd.DataFrame(test_set, columns=["source", "sent_id", "label"])
test_df["sentence"] = [
    abbreviated[sid] if src == "abbreviated" else corpus_text[sid]
    for src, sid in zip(test_df["source"], test_df["sent_id"])
]

sentences = test_df["sentence"].tolist()
sent_ids = test_df["sent_id"].tolist()
labels = test_df["label"].tolist()

assert len(sentences) == len(labels) == 12

# Full corpus (all nitrogen sentences, in file order)
all_sentences = df["sentence"].tolist()
all_ids = df["sent_id"].tolist()
all_labels = df["cue_label"].tolist()

# Save the test set so steps 2-3 use exactly the same sentences in the same order
test_df.to_json(
    OUT_DIR / "11_test_set.json", orient="records", force_ascii=False, indent=2
)


# TFIDF
from scipy import sparse  # add to the imports


def TFIDF(sent, name, labels=None, table=False):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(sent)
    tfidf_sim = cosine_similarity(tfidf_matrix)
    sparse.save_npz(
        OUT_DIR / f"{name}_matrix.npz", tfidf_matrix
    )  # sparse TF-IDF weights
    np.save(OUT_DIR / f"{name}_sim.npy", tfidf_sim)  # similarity matrix
    if table:
        # Display as a formatted table
        print("TF-IDF Cosine Similarity Matrix:\n")
        print(f"{'':>30s}", end="")
        for i in range(len(sent)):
            print(f"  [{i}]", end="")
        print()

        for i in range(len(sentences)):
            print(f"{labels[i]:>30s}", end="")
            for j in range(len(sentences)):
                print(f" {tfidf_sim[i][j]:5.2f}", end="")
            print()
        # Save the test-set matrix as a labeled table
        short = [f"[{i}]" for i in range(len(labels))]
        sim_df = pd.DataFrame(
            tfidf_sim,
            index=[f"[{i}] {lab}" for i, lab in enumerate(labels)],
            columns=short,
        ).round(2)
        sim_df.to_json(
            OUT_DIR / "12_tfidf_test_similarity.json", orient="index", indent=2
        )
        with open(OUT_DIR / "12_tfidf_test_similarity.md", "w", encoding=enc) as f:
            f.write(sim_df.to_markdown())
    return tfidf_sim


tfidf_sim = TFIDF(sentences, "test", labels=labels, table=True)
tfidf_sim_all = TFIDF(all_sentences, "corpus")


def label_similarity(sim, labs, order=("ecological", "management", "mixed", "none")):
    """Average similarity over all sentence pairs, grouped by the two sentences' labels.
    Within a label, each pair is counted once and a sentence is never paired with itself.
    """
    labs = np.asarray(labs)
    means = pd.DataFrame(index=order, columns=order, dtype=float)
    pairs = pd.DataFrame(index=order, columns=order, dtype=int)
    for a in order:
        for b in order:
            block = sim[np.ix_(labs == a, labs == b)]
            if a == b:
                block = block[np.triu_indices_from(block, k=1)]
            means.loc[a, b] = block.mean()
            pairs.loc[a, b] = block.size
    return means.round(3), pairs


label_means, label_pairs = label_similarity(tfidf_sim_all, all_labels)
print("\nTF-IDF average similarity by cue label (166 sentences):\n")
print(label_means)

label_means.to_json(
    OUT_DIR / "13_tfidf_label_similarity.json", orient="index", indent=2
)
with open(OUT_DIR / "13_tfidf_label_similarity.md", "w", encoding=enc) as f:
    f.write(label_means.to_markdown())
    f.write("\n\nNumber of sentence pairs in each cell:\n\n")
    f.write(label_pairs.to_markdown())

# Save the full matrix for step 3 (rows/columns follow all_ids)
np.save(OUT_DIR / "14_tfidf_similarity_all.npy", tfidf_sim_all)

print(f"\nSaved step 1 outputs to {OUT_DIR}")
