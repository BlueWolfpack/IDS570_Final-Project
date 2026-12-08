# 05-text_cleaning.R
# Shared text-cleaning settings for 10-TF-IDF.r and 40-logistic.r.
# Only defines things - source() it, don't run it on its own.
# Change cleaning HERE and both steps pick it up.

library(quanteda)

# custom stopword list
# keep negations; "however" and "may" add nothing (no "may" as the month)
STOPWORDS <- c(setdiff(stopwords("en"), c("not", "no", "nor")), "however", "may")

# multi-word terms to keep as one token
COMPOUNDS <- c("hairy vetch")   # a plant, not "hairy" + "vetch"

# tokenize -> lowercase -> compound -> drop stopwords
clean_tokens <- function(x) {
  tokens(x,
         remove_punct   = TRUE,
         remove_numbers = TRUE,   # drops "4.73"; keeps "n2o", "no3"
         remove_symbols = TRUE,   # drops ±, °, μ
         remove_url     = TRUE,
         split_hyphens  = FALSE) |>   # keeps "nitrogen-cycling"
    tokens_tolower() |>
    tokens_compound(phrase(COMPOUNDS)) |>
    tokens_remove(STOPWORDS)
}