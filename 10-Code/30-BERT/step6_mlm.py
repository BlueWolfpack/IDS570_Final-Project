"""
BERT step 6: masked language modeling

Each probe is a sentence from (or closely based on) the corpus with one word replaced
by [MASK]. Two models guess the missing word:
    bert-base-uncased                 general English (Wikipedia + books), as in the tutorial
    allenai/scibert_scivocab_uncased  scientific papers
Because we know the original word, we can also score how highly each model ranks it.

Probe types
    domain term   a soil-science word is masked: does the model know the field?
    concept       "nitrogen" itself is masked, once in each use (ecological,
                  management, measured): is the concept equally predictable in each?

Outputs
    30-Outputs/20-Files/30-bert
        60_mlm_predictions.json / .md    top 5 guesses per probe and model
        61_mlm_answer_scores.json / .md  rank and probability of the original word
"""

from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "30-Outputs" / "20-Files" / "30-bert"
OUT_DIR.mkdir(parents=True, exist_ok=True)
enc = "utf-8"
TOP_N = 5

MODELS = {
    "BERT": "bert-base-uncased",
    "SciBERT": "allenai/scibert_scivocab_uncased",
}

# (probe name, type, source, sentence with [MASK], original word)
PROBES = [
    (
        "Organic to ? nitrogen",
        "domain term",
        "text1.2",
        "Soil microbes transform organic nitrogen into [MASK] nitrogen, which is available to plants.",
        "inorganic",
    ),
    (
        "? nutrients",
        "domain term",
        "text1.1",
        "Nitrogen is one of the most common [MASK] nutrients for primary production in terrestrial ecosystems.",
        "limiting",
    ),
    (
        "Fungi compete for ?",
        "domain term",
        "text2.2 (shortened)",
        "Ectomycorrhizal fungi compete with free-living soil microbes for [MASK].",
        "nitrogen",
    ),
    (
        "N2O emitted from ?",
        "domain term",
        "text41.6",
        "In agricultural soil, nitrous oxide is emitted from [MASK] and soil nitrogen.",
        "fertilizer",
    ),
    (
        "Nitrification leads to nitrogen ?",
        "domain term",
        "text85.2 (shortened)",
        "Excessive nitrification leads to nitrogen [MASK].",
        "loss",
    ),
    (
        "Plants take up ? (ecological)",
        "concept",
        "text7.1",
        "Nitrogen is an essential plant nutrient, and plants can take up [MASK] from several "
        "sources, including via mycorrhizal fungal associations.",
        "nitrogen",
    ),
    (
        "Dairy farm ? surplus (management)",
        "concept",
        "text72.8",
        "The Hokkaido dairy farms had a smaller [MASK] surplus and higher nitrogen use "
        "efficiency than farms in other countries.",
        "nitrogen",
    ),
    (
        "Total carbon and ? (measured)",
        "concept",
        "text88.6",
        "We found that inorganic-nitrogen, total carbon and [MASK], and soil pH were "
        "positively correlated to the nitrification potential.",
        "nitrogen",
    ),
]


def predict(tokenizer, model, sentence, answer):
    """Top guesses for [MASK], plus the rank and probability of the original word."""
    inputs = tokenizer(sentence, return_tensors="pt")
    mask_pos = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero()[0].item()
    with torch.no_grad():
        logits = model(**inputs).logits[0, mask_pos]  # one score per vocabulary word
    probs = torch.softmax(logits, dim=-1)  # scores -> probabilities

    top = torch.topk(probs, TOP_N)
    guesses = [
        (tokenizer.decode([int(i)]).strip(), float(p))
        for p, i in zip(top.values, top.indices)
    ]

    # The answer can only be scored if it is a single token in this model's vocabulary
    pieces = tokenizer.tokenize(answer)
    if len(pieces) == 1:
        aid = tokenizer.convert_tokens_to_ids(pieces[0])
        rank = int((probs > probs[aid]).sum().item()) + 1  # 1 = model's top guess
        prob = float(probs[aid])
    else:
        rank, prob = None, None  # split into word pieces
    return guesses, rank, prob, pieces


pred_rows, score_rows = [], []
for model_label, model_name in MODELS.items():
    print(f"\nLoading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval()

    for name, ptype, source, sentence, answer in PROBES:
        guesses, rank, prob, pieces = predict(tokenizer, model, sentence, answer)
        print(f"\n[{model_label}] {sentence}")
        for word, p in guesses:
            print(f"  -> {word:15s} (score: {p:.3f})")
        print(
            f"  original word '{answer}': "
            + (
                f"rank {rank}, probability {prob:.3f}"
                if rank
                else f"not one token for this model ({' + '.join(pieces)})"
            )
        )

        pred_rows.append(
            {
                "Probe": name,
                "Type": ptype,
                "Model": model_label,
                **{
                    f"Guess {k + 1}": f"{w} ({p:.2f})"
                    for k, (w, p) in enumerate(guesses)
                },
            }
        )
        score_rows.append(
            {
                "Probe": name,
                "Type": ptype,
                "Source": source,
                "Original word": answer,
                "Model": model_label,
                "Rank of original": rank if rank else "n/a (word pieces)",
                "Probability of original": (
                    round(prob, 3) if prob is not None else "n/a"
                ),
            }
        )

# ---------------------------------------------------------------------------
# Save: predictions table, and a wide table comparing the two models per probe
# ---------------------------------------------------------------------------
pred_df = pd.DataFrame(pred_rows)
pred_df.to_json(
    OUT_DIR / "60_mlm_predictions.json", orient="records", force_ascii=False, indent=2
)
with open(OUT_DIR / "60_mlm_predictions.md", "w", encoding=enc) as f:
    f.write(pred_df.to_markdown(index=False))

scores = pd.DataFrame(score_rows)
scores.to_json(
    OUT_DIR / "61_mlm_answer_scores.json", orient="records", force_ascii=False, indent=2
)
wide = scores.pivot_table(
    index=["Probe", "Type", "Original word"],
    columns="Model",
    values=["Rank of original", "Probability of original"],
    aggfunc="first",
    sort=False,
)
wide.columns = [
    f"{model}: {stat.replace(' of original', '')}" for stat, model in wide.columns
]
wide = wide.reset_index()
print("\nOriginal word, by model:\n")
print(wide.to_string(index=False))
with open(OUT_DIR / "61_mlm_answer_scores.md", "w", encoding=enc) as f:
    f.write(wide.to_markdown(index=False))

print(f"\nSaved step 6 outputs to {OUT_DIR}")
