"""
BERT step 4b: MDS projection with cosine distance (tutorial Part VII, MDS)

Inputs
    30-Outputs/20-Files/30-bert
        10_cue_nitrogen_sentences_labeled.json   cue labels and study countries (166 sentences)
        11_test_set.json                         test sentences to label on the plot
        20_bert_embeddings_all.npy               166 x 384 embeddings from step 2

Outputs
    30-Outputs/10-Figures/30-bert
        42_mds_cue_labels.png                    MDS, colored by cue label
        43_mds_countries.png                     MDS, colored by study country
    30-Outputs/20-Files/30-bert
        42_mds_coordinates.json                  2D coordinates for every sentence
        42_mds_summary.json / .md                how well the 2D map keeps the real distances
        44_mds_countries_named_only.png          same layout, sentences with no place named hidden
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS
from sklearn.metrics.pairwise import cosine_distances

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
highlight = (
    test_df[test_df["source"] == "corpus"].set_index("sent_id")["label"].to_dict()
)


def country_group(countries):
    """Same grouping as the PCA script."""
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
# MDS: place points in 2D so that their distances match the cosine distances
# ---------------------------------------------------------------------------
dist = cosine_distances(embeddings)
dist = np.clip(dist, 0, None)  # remove tiny negative values from rounding
np.fill_diagonal(dist, 0)

mds = MDS(
    n_components=2,
    metric="precomputed",  # scikit-learn 1.9 name for dissimilarity="precomputed"
    metric_mds=True,  # scikit-learn 1.9 name for metric=True
    init="classical_mds",
    random_state=42,
)
coords = mds.fit_transform(dist)
df["mds_x"], df["mds_y"] = coords[:, 0], coords[:, 1]

# How well does the 2D map keep the real distances? (Kruskal's stress-1: 0 = perfect)
d_true = squareform(dist, checks=False)
d_map = pdist(coords)
stress1 = float(np.sqrt(((d_true - d_map) ** 2).sum() / (d_true**2).sum()))
corr = float(np.corrcoef(d_true, d_map)[0, 1])
print(
    f"Stress-1: {stress1:.3f}   correlation between real and 2D distances: {corr:.3f}"
)

# ---------------------------------------------------------------------------
# Plot helper (same layout as the PCA script)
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


def plot(color_col, colors, title, fname, hide=()):
    """hide: groups to leave off the plot. Coordinates are not recomputed, so the
    remaining points stay exactly where they are in the full plot."""
    shown = df[~df[color_col].isin(hide)]
    fig, ax = plt.subplots(figsize=(10, 7))
    for group, color in colors.items():
        if group in hide:
            continue
        sub = df[df[color_col] == group]
        if sub.empty:
            continue
        ax.scatter(
            sub["mds_x"],
            sub["mds_y"],
            c=color,
            marker=MARKERS.get(group, "o"),
            s=22 if group in BACKGROUND else 45,
            alpha=0.9,
            edgecolors="white",  # thin white ring separates overlapping points
            linewidths=0.6,
            zorder=1 if group in BACKGROUND else 2,
            label=f"{group} (n={len(sub)})",
        )
    for sid, label in highlight.items():
        if sid not in set(shown["sent_id"]):
            continue
        row = df[df["sent_id"] == sid].iloc[0]
        ax.annotate(
            label,
            (row["mds_x"], row["mds_y"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7,
        )
    ax.set_xlabel("MDS dimension 1")
    ax.set_ylabel("MDS dimension 2")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIG_DIR / fname}")


plot(
    "cue_label",
    LABEL_COLORS,
    'BERT sentence embeddings of "nitrogen" sentences: MDS (cosine), by cue label',
    "42_mds_cue_labels.png",
)
plot(
    "country_group",
    COUNTRY_COLORS,
    'BERT sentence embeddings of "nitrogen" sentences: MDS (cosine), by study country',
    "43_mds_countries.png",
)
plot(
    "country_group",
    COUNTRY_COLORS,
    'BERT sentence embeddings of "nitrogen" sentences: MDS (cosine), sentences with a named place',
    "44_mds_countries_named_only.png",
    hide=("No place named",),
)
# ---------------------------------------------------------------------------
# Save coordinates and the fit summary
# ---------------------------------------------------------------------------
df[["sent_id", "cue_label", "country_group", "mds_x", "mds_y"]].round(4).to_json(
    DATA_DIR / "42_mds_coordinates.json", orient="records", indent=2
)

summary = pd.DataFrame(
    [
        {
            "Sentences": len(df),
            "Stress-1 (0 = perfect)": round(stress1, 3),
            "Correlation, real vs 2D distances": round(corr, 3),
        }
    ]
)
summary.to_json(DATA_DIR / "42_mds_summary.json", orient="records", indent=2)
with open(DATA_DIR / "42_mds_summary.md", "w", encoding=enc) as f:
    f.write(summary.to_markdown(index=False))
