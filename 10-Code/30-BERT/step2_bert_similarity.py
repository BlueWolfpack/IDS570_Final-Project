"""
BERT step 2: sentence embeddings with all-MiniLM-L6-v2 (tutorial Part V)

Inputs
    30-Outputs/20-Files/30-bert
        10_cue_nitrogen_sentences_labeled.json  all 166 nitrogen sentences with cue labels
        11_test_set.json                        the 12 test sentences (from step 1)

Outputs
    30-Outputs/20-Files/30-bert
        20_bert_embeddings_all.npy              166 x 384 sentence embeddings (rows follow the labeled file)
        21_bert_test_similarity.json / .md      12 x 12 BERT cosine similarity, labeled
        22_bert_label_similarity.json / .md     average similarity within/between cue labels (166 sentences)
        23_bert_similarity_all.npy              166 x 166 BERT similarity
"""

# Model choice: the tutorial suggests checking the MTEB leaderboard. MiniLM is general-purpose,
# while a science-trained model would understand this vocabulary better. MiniLM is the main
# model here to match the class; a scientific model can be an optional comparison.

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "30-Outputs" / "20-Files" / "30-bert"
OUT_DIR.mkdir(parents=True, exist_ok=True)
enc = "utf-8"

# Load the same sentences step 1 used (from its saved files, so step 1 doesn't rerun)
df = pd.read_json(OUT_DIR / "10_cue_nitrogen_sentences_labeled.json", encoding=enc)
test_df = pd.read_json(OUT_DIR / "11_test_set.json", encoding=enc)

sentences = test_df["sentence"].tolist()
labels = test_df["label"].tolist()
all_sentences = df["sentence"].tolist()
all_labels = df["cue_label"].tolist()

# Load a sentence-transformer model
# all-MiniLM-L6-v2 is a lightweight, fast model good for similarity tasks
model = SentenceTransformer("all-MiniLM-L6-v2")


def BERT_sim(sent, labels=None, table=False):
    # Encode the sentences into 384-dimensional vectors
    embeddings = model.encode(sent)

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Each sentence is now a vector of {embeddings.shape[1]} numbers.\n")

    # Compute BERT-based similarity
    bert_cos_sim = cosine_similarity(embeddings)

    if table:
        print("BERT Cosine Similarity Matrix:\n")
        print(f"{'':>30s}", end="")
        for i in range(len(sent)):
            print(f"  [{i}]", end="")
        print()

        for i in range(len(sent)):
            print(f"{labels[i]:>30s}", end="")
            for j in range(len(sent)):
                print(f" {bert_cos_sim[i][j]:5.2f}", end="")
            print()
    return embeddings, bert_cos_sim


_, bert_sim = BERT_sim(sentences, labels=labels, table=True)
embeddings_all, bert_sim_all = BERT_sim(all_sentences)

# Save the test-set matrix as a labeled table (same layout as step 1)
short = [f"[{i}]" for i in range(len(labels))]
sim_df = pd.DataFrame(
    bert_sim,
    index=[f"[{i}] {lab}" for i, lab in enumerate(labels)],
    columns=short,
).round(2)
sim_df.to_json(OUT_DIR / "21_bert_test_similarity.json", orient="index", indent=2)
with open(OUT_DIR / "21_bert_test_similarity.md", "w", encoding=enc) as f:
    f.write(sim_df.to_markdown())


# Within- vs between-label similarity (same function as step 1)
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


label_means, label_pairs = label_similarity(bert_sim_all, all_labels)
print("\nBERT average similarity by cue label (166 sentences):\n")
print(label_means)

label_means.to_json(OUT_DIR / "22_bert_label_similarity.json", orient="index", indent=2)
with open(OUT_DIR / "22_bert_label_similarity.md", "w", encoding=enc) as f:
    f.write(label_means.to_markdown())
    f.write("\n\nNumber of sentence pairs in each cell:\n\n")
    f.write(label_pairs.to_markdown())

# Save embeddings and the full matrix for later steps (rows follow the labeled file)
np.save(OUT_DIR / "20_bert_embeddings_all.npy", embeddings_all)
np.save(OUT_DIR / "23_bert_similarity_all.npy", bert_sim_all)

print(f"\nSaved step 2 outputs to {OUT_DIR}")
