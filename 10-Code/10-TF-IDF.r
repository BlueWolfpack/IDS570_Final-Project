library(tibble)
library(dplyr)
library(readr)
library(ggplot2)
library(quanteda)
library(quanteda.textstats)
library(jsonlite)
library(patchwork)
library(stringr)
library(knitr)

# Project folder = one level above this script (works on any computer).
# Rscript: found from the script's own path. RStudio "Source": uses the working
# directory, so set it to the project folder first (Session > Set Working Directory).
script_arg   <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
PROJECT_ROOT <- if (length(script_arg)) normalizePath(file.path(dirname(script_arg), ".."), winslash = "/") else getwd()
if (!dir.exists(file.path(PROJECT_ROOT, "00-Data"))) {
  stop("Can't find 00-Data in ", PROJECT_ROOT, ". Run from the project folder.")
}
CUE_PATH  <- file.path(PROJECT_ROOT, "00-Data/cue_lists.json")
FIG_DIR   <- file.path(PROJECT_ROOT, "30-Outputs/10-Figures/10-TF-IDF")
OUT_DIR   <- file.path(PROJECT_ROOT, "30-Outputs/20-Files/10-TF-IDF")      # tables for RESULTS.md
SENT_PATH <- file.path(OUT_DIR, "nitrogen_sentences.json")                 # read by 20-spaCy.py
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

# stop early with a clear message if an input is missing
for (p in c(CUE_PATH, file.path(PROJECT_ROOT, "00-Data/n_labeled_abstracts.json"))) {
  if (!file.exists(p)) stop("Missing input: ", p)
}

source(file.path(PROJECT_ROOT, "10-Code/05-text_cleaning.R"))   # STOPWORDS, clean_tokens()

abstracts <- fromJSON(file.path(PROJECT_ROOT, "00-Data/n_labeled_abstracts.json"))[-1,] # drop the notes obj in row 1
cues <- fromJSON(CUE_PATH)   # same cue lists the BERT and logistic steps use

save_md <- function(df, name) {
  writeLines(kable(df, format = "pipe", row.names = FALSE), file.path(OUT_DIR, name))
}


# for obtaining the number of occurrences per abstract, total occurrences, and distribution of the work "nitrogen"
pattern <- regex("\\bnitrogen(?!ase)", ignore_case = TRUE)

# Occurrences per abstract
abstracts$n_nitrogen <- str_count(abstracts$abstract, pattern)

# Total occurrences
sum(abstracts$n_nitrogen, na.rm = TRUE)

# Distribution across documents (needed for Step 1)
sum(abstracts$n_nitrogen > 0, na.rm = TRUE)   # abstracts that mention nitrogen
table(abstracts$n_nitrogen)                   # how many abstracts have 0, 1, 2, ... mentions



p_dist <- ggplot(abstracts, aes(x = n_nitrogen)) +
  geom_bar(fill = "steelblue") +
  geom_text(stat = "count", aes(label = after_stat(count)), vjust = -0.4, size = 3) +
  scale_x_continuous(breaks = 0:max(abstracts$n_nitrogen)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
  labs(title = 'Mentions of "nitrogen" per abstract',
       x = 'Number of mentions', y = "Number of abstracts") +
  theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank())

p_dist

ggsave(file.path(FIG_DIR, "nitrogen_distribution.png"), p_dist,
       width = 8, height = 5, dpi = 300)

corp <- corpus(abstracts, text_field = "abstract")

# Split sentences before cleaning
sents <- corpus_reshape(corp, to = "sentences")
sents <- corpus_subset(sents, 
                       grepl("\\bnitrogen(?!ase)",
                             as.character(sents),
                             ignore.case = TRUE,
                             perl = TRUE))

# saving sentences to a dataframe/json
sent_df <- data.frame(sent_id  = docnames(sents),
                      doc_id   = docid(sents),
                      title    = docvars(sents, "title"),
                      sentence = as.character(sents))

write_json(sent_df, SENT_PATH,
           pretty = TRUE,        # indented, readable on GitHub
           auto_unbox = TRUE)    # "sentence": "..." instead of "sentence": ["..."]

# Check that it reads back the same
check <- fromJSON(SENT_PATH)
nrow(check) == nrow(sent_df)

# tokenized/cleaned (settings in 05-text_cleaning.r)
toks <- clean_tokens(sents)

# Drop concept word and weak-label cue words (avoids leakage)
# cue lists come from 00-Data/cue_lists.json (edit them there)
cues_ecological         <- cues$ecological
cues_management         <- cues$management
cues_management_phrases <- cues$management_phrases

toks_cmp <- tokens_compound(toks, phrase(cues_management_phrases))  # "nitrous oxide" -> "nitrous_oxide"
mgmt_all <- c(cues_management, gsub(" ", "_", cues_management_phrases))

has_eco  <- ntoken(tokens_select(toks_cmp, cues_ecological)) > 0
has_mgmt <- ntoken(tokens_select(toks_cmp, mgmt_all)) > 0

docvars(sents, "label") <- ifelse(has_eco & !has_mgmt, "ecological",
                                  ifelse(has_mgmt & !has_eco, "management", NA))
table(docvars(sents, "label"), useNA = "ifany")

# Features without the cues (avoids leakage)
toks_lr <- tokens_remove(toks_cmp, c("nitrogen", cues_ecological, mgmt_all))

# Drop one-letter leftovers like the "n" in "kg n ha-1"
toks_lr <- tokens_select(toks_lr, min_nchar = 2)

# Build the DFM, trim rare terms, then weight
dfmat <- dfm(toks_lr)
dfmat <- dfm_trim(dfmat, min_docfreq = 2)   # term must appear in 2+ sentences
dfmat_tfidf <- dfm_tfidf(dfmat)

# get top features
top_feats <- topfeatures(dfmat, 25)

# get top features when stemmed (stemmed first, then trimmed)
stem_dfm <- dfm_trim(dfm_wordstem(dfm(toks_lr)), min_docfreq = 2)
stem_top_feats <- topfeatures(stem_dfm, 25)

# print plots
plot_top <- function(feats, title) {
  df <- data.frame(feature = names(feats), freq = as.numeric(feats))
  ggplot(df, aes(x = freq, y = reorder(feature, freq))) +
    geom_col(fill = "steelblue") +
    geom_text(aes(label = freq), hjust = -0.2, size = 3) +
    scale_x_continuous(expand = expansion(mult = c(0, 0.1))) +
    labs(title = title, x = "Frequency", y = NULL) +
    theme_minimal(base_size = 11) +
    theme(panel.grid.major.y = element_blank())
}

p1 <- plot_top(top_feats,      "Top 25 features (unstemmed)")
p2 <- plot_top(stem_top_feats, "Top 25 features (stemmed)")

p1 + p2   # side by side

ggsave(file.path(FIG_DIR, "top_features_unstemmed.png"), p1, width = 7, height = 6, dpi = 300)
ggsave(file.path(FIG_DIR, "top_features_stemmed.png"),   p2, width = 7, height = 6, dpi = 300)
ggsave(file.path(FIG_DIR, "top_features.png"), p1 + p2, width = 11, height = 6, dpi = 300)

# save Both side by side in one image
combined <- patchwork::wrap_plots(p1, p2)
ggsave(file.path(FIG_DIR, "10-top_features_both.png"), combined, width = 12, height = 6, dpi = 300)


# ---- Tables for RESULTS.md ----------------------------------------------
counts <- data.frame(
  measure = c("Abstracts in corpus", "Abstracts mentioning nitrogen",
              "Mentions of nitrogen", "Sentences containing nitrogen"),
  value   = c(nrow(abstracts), sum(abstracts$n_nitrogen > 0, na.rm = TRUE),
              sum(abstracts$n_nitrogen, na.rm = TRUE), ndoc(sents))
)
save_md(counts, "10_nitrogen_counts.md")

labs_tab <- table(docvars(sents, "label"), useNA = "ifany")
label_counts <- data.frame(
  label     = ifelse(is.na(names(labs_tab)), "mixed or none", names(labs_tab)),
  sentences = as.integer(labs_tab)
)
save_md(label_counts, "11_cue_label_counts.md")

top_table <- data.frame(
  rank      = seq_along(top_feats),
  unstemmed = names(top_feats),
  n         = as.integer(top_feats),
  stemmed   = names(stem_top_feats)[seq_along(top_feats)],
  n_stemmed = as.integer(stem_top_feats)[seq_along(top_feats)]
)
save_md(top_table, "12_top_features.md")

cat("Saved figures to", FIG_DIR, "\nSaved tables to", OUT_DIR, "\n")
