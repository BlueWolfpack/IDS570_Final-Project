"""
BERT step 5b: charts of the semantic search results

Inputs
    30-Outputs/20-Files/30-bert
        50_search_results.json                   top 10 hits per query (from step 5)

Outputs
    30-Outputs/10-Figures/30-bert
        53_search_label_mix.png                  cue labels among each query's top 10
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "30-Outputs" / "20-Files" / "30-bert"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = PROJECT_ROOT / "30-Outputs" / "10-Figures" / "30-bert"
FIG_DIR.mkdir(parents=True, exist_ok=True)

res = pd.read_json(DATA_DIR / "50_search_results.json", encoding="utf-8")
TOP_K = int(res["rank"].max())

# One color per cue label (colorblind-checked)
LABELS = ["ecological", "management", "mixed", "none"]
COLORS = {
    "ecological": "#257de0",
    "management": "#f47230",
    "mixed": "#00b894",
    "none": "#8c8c8c",
}
TEXT = "#222222"
MUTED = "#666666"
BAR_H = 0.6  # bar thickness
GAP_Y = 0.09  # space above/below a matching segment before its outline
GAP_X = 0.03  # space at its ends (kept small so it stays off the next segment)

# Queries in the order they were run, with their expected label
queries = res.drop_duplicates("query_name")[["query_name", "expected_label"]]
queries["expected_label"] = queries["expected_label"].fillna("")


def ylabel(row):
    exp = row["expected_label"]
    return f"{row['query_name']}\n" + (
        f"(expected: {exp})" if exp else "(no expected label)"
    )


# Count of each label among each query's hits, rows in query order
counts = (
    res.groupby(["query_name", "cue_label"])
    .size()
    .unstack(fill_value=0)
    .reindex(index=queries["query_name"], columns=LABELS, fill_value=0)
)

# ---------------------------------------------------------------------------
# Stacked bars, one per query, segments = cue labels of the top 10
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.2))
y = range(len(queries))[::-1]  # first query at the top
left = [0] * len(queries)

for lab in LABELS:
    vals = counts[lab].tolist()
    ax.barh(
        list(y),
        vals,
        left=left,
        height=BAR_H,
        color=COLORS[lab],
        edgecolor="white",
        linewidth=2,
        label=lab,
    )
    for yi, l, v in zip(y, left, vals):  # count inside each segment
        if v > 0:
            ax.text(
                l + v / 2,
                yi,
                str(v),
                ha="center",
                va="center",
                fontsize=10,
                color="white",
                fontweight="bold",
            )
    left = [l + v for l, v in zip(left, vals)]

# Outline the segment that matches the expected label, and say how many matched
for yi, (_, q) in zip(y, queries.iterrows()):
    exp = q["expected_label"]
    if exp in LABELS:
        start = sum(counts.loc[q["query_name"], l] for l in LABELS[: LABELS.index(exp)])
        n = counts.loc[q["query_name"], exp]
        if n:
            # dark outline drawn a little outside the segment, leaving a white gap
            # between it and the color so it stands out on any fill
            ax.add_patch(
                Rectangle(
                    (start - GAP_X, yi - BAR_H / 2 - GAP_Y),
                    n + 2 * GAP_X,
                    BAR_H + 2 * GAP_Y,
                    fill=False,
                    edgecolor=TEXT,
                    linewidth=2.5,
                    clip_on=False,
                    zorder=4,
                )
            )
        note = f"{n}/{TOP_K} match"
    else:
        note = "no expected label"
    ax.text(TOP_K + 0.2, yi, note, va="center", fontsize=9, color=TEXT)

ax.set_yticks(list(y))
ax.set_yticklabels([ylabel(r) for _, r in queries.iterrows()], fontsize=9, color=TEXT)
ax.set_xlim(-0.15, TOP_K + 1.6)  # a little room left of 0 for the outline
ax.set_xticks(range(0, TOP_K + 1, 2))
ax.set_xlabel(f"Number of the top {TOP_K} hits", color=MUTED)
ax.set_title(
    "Semantic search: cue labels of each query's top 10 hits\n"
    "(outlined segment = hits with the expected label)",
    fontsize=11,
    color=TEXT,
)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=MUTED)
ax.legend(
    ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13), fontsize=9
)
plt.tight_layout()
plt.savefig(FIG_DIR / "53_search_label_mix.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"saved {FIG_DIR / '53_search_label_mix.png'}")
