#!/usr/bin/env bash
# Run the whole analysis from scratch. Creates 30-Outputs and everything in it,
# then builds RESULTS.md. Needs only 00-Data and 10-Code.
#
# From the project folder, with the Python environment activated:
#     bash 10-Code/00-run_all.sh
#
# Stops at the first script that fails, so later steps never run on stale inputs.

set -euo pipefail
cd "$(dirname "$0")/.."          # project folder, wherever this was called from

run() {
    echo
    echo "=== $* ==="
    "$@"
}

run Rscript 10-Code/10-TF-IDF.r                       # Step 1: counts, TF-IDF, nitrogen sentences
run python  10-Code/20-spaCy.py                       # Step 2: NER and study places
run python  10-Code/30-BERT/step0_cue_labels.py       # Step 3: cue labels for each sentence
run python  10-Code/30-BERT/step1_tfidf_baseline.py
run python  10-Code/30-BERT/step2_bert_similarity.py
run python  10-Code/30-BERT/step3_trio_comparison.py
run python  10-Code/30-BERT/step4_visualize_pca.py
run python  10-Code/30-BERT/step4_visualize_mds.py
run python  10-Code/30-BERT/step5_semantic_search.py
run python  10-Code/30-BERT/step5b_plot_semantics.py
run python  10-Code/30-BERT/step6_mlm.py
run Rscript 10-Code/40-logistic.r                     # Step 4: logistic regression
run python  10-Code/90-build_results.py               # RESULTS.md

echo
echo "Done. Outputs in 30-Outputs/, report tables in RESULTS.md"
