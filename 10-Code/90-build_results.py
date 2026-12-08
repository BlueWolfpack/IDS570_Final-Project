"""
Build RESULTS.md from the tables and figures that the analysis scripts save.

Run after any analysis script:
    python 10-Code/90-build_results.py

Each section pulls from files in 30-Outputs. A file that doesn't exist yet is
shown as "not generated yet" instead of stopping the build, so you can run this
at any point. Add new sections to SECTIONS as you finish each step.

Edit captions here, not in RESULTS.md: RESULTS.md is overwritten on every run.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 10-Code -> project root
FILES = PROJECT_ROOT / "30-Outputs" / "20-Files"
FIGS = PROJECT_ROOT / "30-Outputs" / "10-Figures"
# one subfolder per step, same names under 20-Files and 10-Figures
TFIDF = FILES / "10-TF-IDF"
SPACY = FILES  # 20-spaCy.py writes to 20-Files directly
BERT = FILES / "30-bert"
LOGIT = FILES / "40-logit"
TFIDF_FIGS = FIGS / "10-TF-IDF"
BERT_FIGS = FIGS / "30-bert"
LOGIT_FIGS = FIGS / "40-logit"
OUT_PATH = PROJECT_ROOT / "RESULTS.md"

enc = "utf-8"
missing = []


# ---------------------------------------------------------------------------
# Building blocks: each returns a Markdown string
# ---------------------------------------------------------------------------
def md_file(path):
    """Paste a Markdown table that a script already saved (e.g. 12_tfidf_test_similarity.md)."""
    if not path.exists():
        missing.append(path)
        return f"_Not generated yet: `{path.relative_to(PROJECT_ROOT).as_posix()}`_\n"
    return path.read_text(encoding=enc).strip() + "\n"


def figure(path, alt):
    """Embed a figure with a path relative to RESULTS.md, so it displays on GitHub."""
    if not path.exists():
        missing.append(path)
        return f"_Not generated yet: `{path.relative_to(PROJECT_ROOT).as_posix()}`_\n"
    rel = path.relative_to(PROJECT_ROOT).as_posix().replace(" ", "%20")
    return f"![{alt}]({rel})\n"


def test_set_table(path):
    """The 12 test sentences, numbered to match the similarity matrix."""
    if not path.exists():
        missing.append(path)
        return f"_Not generated yet: `{path.relative_to(PROJECT_ROOT).as_posix()}`_\n"
    df = pd.read_json(path, encoding=enc)
    table = pd.DataFrame(
        {
            "#": [f"[{i}]" for i in range(len(df))],
            "Label": df["label"],
            "Sentence ID": df["sent_id"],
            "Sentence": df["sentence"].str.replace("|", "\\|", regex=False),
        }
    )
    return table.to_markdown(index=False) + "\n"


def text(s):
    return s.strip() + "\n"


def json_counts(path, columns, top=None):
    """Turn a {name: count} JSON file (as 20-spaCy.py saves them) into a table."""
    if not path.exists():
        missing.append(path)
        return f"_Not generated yet: `{path.relative_to(PROJECT_ROOT).as_posix()}`_\n"
    data = pd.read_json(path, typ="series", encoding=enc)
    df = data.reset_index()
    df.columns = columns
    if top:
        df = df.head(top)
    return df.to_markdown(index=False) + "\n"


def mislabel_table(path):
    """Entities spaCy tagged as places that are not places (nitrogen_place_mislabels.json)."""
    if not path.exists():
        missing.append(path)
        return f"_Not generated yet: `{path.relative_to(PROJECT_ROOT).as_posix()}`_\n"
    data = pd.read_json(path, encoding=enc).T.reset_index()
    data.columns = ["Entity", "Count", "Actually"]
    return data.to_markdown(index=False) + "\n"


# ---------------------------------------------------------------------------
# Report contents, in order: (heading level, heading, list of blocks)
# ---------------------------------------------------------------------------
SECTIONS = [
    (
        2,
        'Step 1: Frequency and TF-IDF of "nitrogen" (quanteda)',
        [
            text(
                "Counts use the expanded corpus (abbreviations defined in each abstract were "
                "spelled out). Sentences were split with quanteda and kept if they contain "
                '"nitrogen" (not "nitrogenase").'
            ),
            md_file(TFIDF / "10_nitrogen_counts.md"),
            figure(TFIDF_FIGS / "nitrogen_distribution.png", "Mentions of nitrogen per abstract"),
        ],
    ),
    (
        3,
        "1.1 Cue-word labels",
        [
            text(
                "Each sentence labeled ecological or management if it contains cue words "
                "from only one list (`00-Data/cue_lists.json`); sentences with both or neither "
                "are unlabeled."
            ),
            md_file(TFIDF / "11_cue_label_counts.md"),
        ],
    ),
    (
        3,
        "1.2 Top features",
        [
            text(
                'Raw counts after removing stopwords, "nitrogen", one-letter tokens and all '
                "cue words; terms kept if they appear in at least 2 sentences."
            ),
            md_file(TFIDF / "12_top_features.md"),
            figure(TFIDF_FIGS / "10-top_features_both.png", "Top 25 features, unstemmed and stemmed"),
        ],
    ),
    (
        2,
        "Step 2: Named entity recognition (spaCy)",
        [
            text(
                "`en_core_web_sm` run on the 166 nitrogen sentences and on the full abstracts. "
                "Place entities (GPE/LOC) were reviewed by hand: real places were grouped by "
                "country, and non-places were set aside as mislabels."
            ),
        ],
    ),
    (
        3,
        "2.1 Entity types in the full abstracts",
        [
            json_counts(SPACY / "corpus_label_counts.json", ["Entity type", "Count"]),
        ],
    ),
    (
        3,
        "2.2 Study places in the nitrogen sentences",
        [
            text(
                "Places named anywhere in an abstract are attached to that abstract's "
                "nitrogen sentences, so counts are sentences per place."
            ),
            json_counts(SPACY / "nitrogen_country_counts.json", ["Country or region", "Sentences"]),
            text("Individual place names:"),
            json_counts(SPACY / "nitrogen_place_counts.json", ["Place", "Sentences"]),
        ],
    ),
    (
        3,
        "2.3 Mislabeled place entities",
        [
            text("GPE/LOC entities that are not places (mostly taxa, genes and chemicals):"),
            mislabel_table(SPACY / "nitrogen_place_mislabels.json"),
        ],
    ),
    (
        2,
        'Step 3: Contextual meaning of "nitrogen" (BERT)',
        [
            text(
                "Following the Week 11 tutorial: a TF-IDF baseline, then sentence embeddings "
                "with `all-MiniLM-L6-v2`, compared on a 12-sentence test set and on all 166 "
                "nitrogen sentences."
            ),
        ],
    ),
    (
        3,
        "3.1 Test set",
        [
            text(
                "Hand-picked sentences that each test one thing: notation variants "
                "(original abbreviated text vs. the expanded text used in the corpus), a "
                "paraphrase pair, ecological and management uses, one sentence with both "
                "uses, and a control."
            ),
            test_set_table(BERT / "11_test_set.json"),
        ],
    ),
    (
        3,
        "3.2 TF-IDF baseline: test-set similarity",
        [
            text(
                "Cosine similarity between TF-IDF vectors (scikit-learn defaults). Row and "
                "column numbers match the test set above."
            ),
            md_file(BERT / "12_tfidf_test_similarity.md"),
        ],
    ),
    (
        3,
        "3.3 TF-IDF baseline: similarity within and between cue labels",
        [
            text(
                "Average cosine similarity over all pairs of the 166 nitrogen sentences, "
                "grouped by the two sentences' cue labels. Diagonal cells compare sentences "
                "with the same label."
            ),
            md_file(BERT / "13_tfidf_label_similarity.md"),
        ],
    ),
    (
        3,
        "3.4 BERT: test-set similarity",
        [
            text(
                "Cosine similarity between `all-MiniLM-L6-v2` sentence embeddings, "
                "for the same 12 sentences as the TF-IDF matrix in 3.2."
            ),
            md_file(BERT / "21_bert_test_similarity.md"),
        ],
    ),
    (
        3,
        "3.5 BERT: similarity within and between cue labels",
        [
            text("Same calculation as 3.3, using BERT embeddings instead of TF-IDF."),
            md_file(BERT / "22_bert_label_similarity.md"),
        ],
    ),
    (
        3,
        "3.6 TF-IDF vs BERT: test-set pairs",
        [
            text(
                "Similarity for the comparisons the test set was designed for. "
                "Averages are used where a comparison covers several pairs."
            ),
            md_file(BERT / "30_pair_comparison.md"),
        ],
    ),
    (
        3,
        "3.7 Do the cue labels separate?",
        [
            text(
                "Within-label vs ecological-management similarity over all 166 sentences. "
                "'Separation in SDs' puts both methods on the same scale."
            ),
            md_file(BERT / "31_label_separation.md"),
        ],
    ),
    (
        3,
        "3.8 Agreement between methods",
        [
            md_file(BERT / "32_method_agreement.md"),
        ],
    ),
    (
        3,
        "3.9 PCA of BERT sentence embeddings",
        [
            text(
                "Each point is one nitrogen sentence; labeled points are test-set sentences."
            ),
            md_file(BERT / "40_pca_summary.md"),
            figure(BERT_FIGS / "40_pca_cue_labels.png", "PCA by cue label"),
            figure(BERT_FIGS / "41_pca_countries.png", "PCA by study country"),
        ],
    ),
    (
        3,
        "3.10 MDS of BERT sentence embeddings (cosine distance)",
        [
            text(
                "MDS places the 166 sentences in 2D so that distances approximate their "
                "cosine distances. The named-places plot uses the same layout with "
                "no-place sentences hidden."
            ),
            md_file(BERT / "42_mds_summary.md"),
            figure(BERT_FIGS / "42_mds_cue_labels.png", "MDS by cue label"),
            figure(BERT_FIGS / "43_mds_countries.png", "MDS by study country"),
            figure(
                BERT_FIGS / "44_mds_countries_named_only.png",
                "MDS by study country, named places only",
            ),
        ],
    ),
    (
        3,
        "3.11 Semantic search",
        [
            text(
                "Five queries, each describing one use of nitrogen, searched against all 166 "
                "sentences with `all-MiniLM-L6-v2`. The summary counts how many of each query's "
                "top 10 hits carry the expected cue label."
            ),
            md_file(BERT / "51_search_summary.md"),
            figure(
                BERT_FIGS / "53_search_label_mix.png",
                "Cue labels of each query's top 10 hits",
            ),
            text("Top 10 hits for every query:"),
            md_file(BERT / "50_search_results.md"),
            text("Hits with no cue words, which the keyword labels miss:"),
            md_file(BERT / "52_search_uncued_hits.md"),
        ],
    ),
    (
        3,
        "3.12 Masked language modeling",
        [
            text(
                "One word masked in each probe sentence; general BERT and SciBERT guess it. "
                'Domain-term probes test field knowledge; concept probes mask "nitrogen" '
                "in its ecological, management and measured uses."
            ),
            md_file(BERT / "61_mlm_answer_scores.md"),
            text("Top 5 guesses per probe and model:"),
            md_file(BERT / "60_mlm_predictions.md"),
        ],
    ),
    (
        2,
        "Step 4: Supervised classification (logistic regression)",
        [
            text(
                "35 management + 35 randomly sampled ecological sentences; TF-IDF with "
                '"nitrogen" and all cue words removed; 5-fold cross-validation grouped by abstract.'
            ),
            md_file(LOGIT / "41_model_comparison.md"),
            md_file(LOGIT / "42_confusion_matrix.md"),
            md_file(LOGIT / "42_class_metrics.md"),
            figure(LOGIT_FIGS / "40_top_features.png", "Top L2 coefficients"),
            md_file(LOGIT / "43_l1_selected.md"),
            text("Misclassified sentences (most confident first):"),
            md_file(LOGIT / "44_misclassified.md"),
            text("Predictions for the 96 sentences not used in training:"),
            md_file(LOGIT / "45_prediction_summary.md"),
            figure(
                LOGIT_FIGS / "41_remaining_probs.png",
                "Predicted probabilities for unused sentences",
            ),
        ],
    ),
]


# ---------------------------------------------------------------------------
# Write RESULTS.md
# ---------------------------------------------------------------------------
parts = [
    "# Results\n",
    f"_Generated by `10-Code/90-build_results.py` on {datetime.now():%Y-%m-%d %H:%M}. "
    "Do not edit by hand: rerun the script after changing an analysis._\n",
]
for level, heading, blocks in SECTIONS:
    parts.append(f"{'#' * level} {heading}\n")
    parts.extend(blocks)

OUT_PATH.write_text("\n".join(parts), encoding=enc)
print(f"saved {OUT_PATH}")
for p in missing:
    print(f"  not generated yet: {p.relative_to(PROJECT_ROOT).as_posix()}")
