"""
BERT step 4a: PCA projection of the sentence embeddings (tutorial Part VII, PCA)

Inputs
    30-Outputs/20-Files/30-bert
        10_cue_nitrogen_sentences_labeled.json   cue labels and study countries (166 sentences)
        11_test_set.json                         test sentences to label on the plot
        20_bert_embeddings_all.npy               166 x 384 embeddings from step 2

Outputs
    30-Outputs/10-Figures/30-bert
        40_pca_cue_labels.png                    PCA, colored by cue label
        41_pca_countries.png                     PCA, colored by study country
    30-Outputs/20-Files/30-bert
        40_pca_coordinates.json                  2D coordinates for every sentence
        40_pca_summary.json / .md                variance explained by each axis
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "30-Outputs" / "20-Files" / "30-bert"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = PROJECT_ROOT / "30-Outputs" / "10-Figures" / "30-bert"
FIG_DIR.mkdir(parents=True, exist_ok=True)
enc = "utf-8"

# ---------------------------------------------------------------------------
# Load embeddings and sentence information (row i of the embeddings = row i of df)
# ---------------------------------------------------------------------------
df = pd.read_json(DATA_DIR / "10_cue_nitrogen_sentences_labeled.json", encoding=enc)
embeddings = np.load(DATA_DIR / "20_bert_embeddings_all.npy")
assert len(df) == embeddings.shape[0]

test_df = pd.read_json(DATA_DIR / "11_test_set.json", encoding=enc)
# Only the corpus versions can be plotted: the abbreviated notation sentences
# are not among the 166 embeddings
highlight = (
    test_df[test_df["source"] == "corpus"].set_index("sent_id")["label"].to_dict()
)


def country_group(countries):
    """One group per sentence for coloring. 'Africa (region)' or 'USA' alone with a
    country is folded into that country's group."""
    c = set(countries)
    if not c:
        return "No place named"
    if c & {"Zambia", "Kenya", "Africa (region)"}:
        return "Africa (Zambia, Kenya)"
    if c & {"Japan"}:
        return "Japan"
    if c & {"China"}:
        return "China"
    if c & {"Netherlands"}:
        return "Netherlands"
    return "Other (Arctic, USA)"


df["country_group"] = df["study_countries"].apply(country_group)

# ---------------------------------------------------------------------------
# PCA: project 384 dimensions down to 2
# ---------------------------------------------------------------------------
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(embeddings)
var = pca.explained_variance_ratio_
print(f"Variance explained: PC1={var[0]:.1%}, PC2={var[1]:.1%}, total={var.sum():.1%}")

df["pca_x"], df["pca_y"] = coords[:, 0], coords[:, 1]

# ---------------------------------------------------------------------------
# Plot helper: one point per sentence, colored by a column, test sentences labeled
# ---------------------------------------------------------------------------
# Colorblind-checked palette (same cue-label colors as the search chart).
# Each group also gets its own marker shape, so color is never the only cue.
LABEL_COLORS = {
    "ecological": "#257de0",  # blue
    "management": "#f47230",  # orange
    "mixed": "#00b894",  # aqua
    "none": "#b0b0b0",  # light gray: background group
}
COUNTRY_COLORS = {
    "Japan": "#6a4ce2",  # violet
    "China": "#ec4647",  # red
    "Netherlands": "#00b894",  # aqua
    "Africa (Zambia, Kenya)": "#f2a600",  # yellow
    "Other (Arctic, USA)": "#008a17",  # green
    "No place named": "#b0b0b0",  # light gray: background group
}
MARKERS = {
    "ecological": "o",
    "management": "s",
    "mixed": "^",
    "none": "o",
    "Japan": "o",
    "China": "s",
    "Netherlands": "^",
    "Africa (Zambia, Kenya)": "D",
    "Other (Arctic, USA)": "v",
    "No place named": "o",
}
BACKGROUND = {"none", "No place named"}  # drawn first, smaller, so they don't hide the rest


def plot(color_col, colors, title, fname):
    fig, ax = plt.subplots(figsize=(10, 7))
    for group, color in colors.items():
        sub = df[df[color_col] == group]
        if sub.empty:
            continue
        ax.scatter(
            sub["pca_x"],
            sub["pca_y"],
            c=color,
            marker=MARKERS.get(group, "o"),
            s=22 if group in BACKGROUND else 45,
            alpha=0.9,
            edgecolors="white",  # thin white ring separates overlapping points
            linewidths=0.6,
            zorder=1 if group in BACKGROUND else 2,
            label=f"{group} (n={len(sub)})",
        )
    for sid, label in highlight.items():  # annotate the test sentences
        row = df[df["sent_id"] == sid].iloc[0]
        ax.annotate(
            label,
            (row["pca_x"], row["pca_y"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7,
        )
    ax.set_xlabel(f"PC1 ({var[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.1%} variance)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIG_DIR / fname}")


plot(
    "cue_label",
    LABEL_COLORS,
    'BERT sentence embeddings of "nitrogen" sentences: PCA, by cue label',
    "40_pca_cue_labels.png",
)
plot(
    "country_group",
    COUNTRY_COLORS,
    'BERT sentence embeddings of "nitrogen" sentences: PCA, by study country',
    "41_pca_countries.png",
)

# ---------------------------------------------------------------------------
# Save coordinates and the variance summary
# ---------------------------------------------------------------------------
df[["sent_id", "cue_label", "country_group", "pca_x", "pca_y"]].round(4).to_json(
    DATA_DIR / "40_pca_coordinates.json", orient="records", indent=2
)

summary = pd.DataFrame(
    [
        {
            "Sentences": len(df),
            "PC1 variance": f"{var[0]:.1%}",
            "PC2 variance": f"{var[1]:.1%}",
            "Total shown in plot": f"{var.sum():.1%}",
        }
    ]
)
summary.to_json(DATA_DIR / "40_pca_summary.json", orient="records", indent=2)
with open(DATA_DIR / "40_pca_summary.md", "w", encoding=enc) as f:
    f.write(summary.to_markdown(index=False))
