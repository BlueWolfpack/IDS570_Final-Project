library(tibble)
library(dplyr)
library(readr)
library(ggplot2)
library(quanteda)
library(quanteda.textstats)
library(jsonlite)
library(patchwork)
library(stringr)

abstracts <- fromJSON("C:/Users/laura/Documents/IDS 570/IDS570_Final-Project/n_labeled_abstracts.json")[-1,] # drop the notes obj in row 1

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

fig_dir <- "C:/Users/laura/Documents/IDS 570/IDS570_Final-Project/30-Figures"
dir.create(fig_dir, showWarnings = FALSE)   # creates it only if it doesn't exist

ggsave(file.path(fig_dir, "nitrogen_distribution.png"), p_dist,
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

write_json(sent_df, "nitrogen_sentences.json",
           pretty = TRUE,        # indented, readable on GitHub
           auto_unbox = TRUE)    # "sentence": "..." instead of "sentence": ["..."]

# Check that it reads back the same
check <- fromJSON("nitrogen_sentences.json")
nrow(check) == nrow(sent_df)

# tokenized/cleaned (for TF-IDF only)
toks <- tokens(sents,
               remove_punct = TRUE,   
               remove_numbers = TRUE, # drops "4.73"; keeps "n2o", "no3"
               remove_symbols = TRUE, # drops ±, °, μ
               remove_url = TRUE,
               split_hyphens = FALSE) # This allows us to keep nitrogen-cycling
toks <- tokens_tolower(toks)

# keep hairy vetch (its a plant) as a token phrase
toks <- tokens_compound(toks, phrase("hairy vetch"))

# custom stopword list 
# there are no instances of "may" appearing as the month
stops <- c(setdiff(stopwords("en"), c("not", "no", "nor")), "however", "may")
toks  <- tokens_remove(toks, stops)

# Drop concept word and weak-label cue words (avoids leakage)
cues_ecological <- c("availab*", "uptake", "acqui*", "nutrient*", "limit*",
                     "supply", "supplie*", "demand", "recover*", "immobili*",
                     "mineraliz*", "nitrification", "denitrif*", 
                     "nitrogen-cycling", "cycling", "cycle", "transformation*", 
                     "fixation", "fixing", "ammonia-oxidi*")

cues_management <- c("loss*", "lost", "leach*", "emission*", "emitted", 
                     "surplus*", "pollut*", "fertili*", "application*", 
                     "applied", "manure*", "residue*", "legume*", "input", 
                     "inputs", "amendment*")
cues_management_phrases <- c("nitrous oxide", "environmental risk*",
                             "cover crop*", "use efficiency")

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

ggsave(file.path(fig_dir, "top_features_unstemmed.png"), p1, width = 7, height = 6, dpi = 300)
ggsave(file.path(fig_dir, "top_features_stemmed.png"),   p2, width = 7, height = 6, dpi = 300)
ggsave(file.path(fig_dir, "top_features.png"), p1 + p2, width = 11, height = 6, dpi = 300)

# save Both side by side in one image
combined <- patchwork::wrap_plots(p1, p2)
ggsave(file.path(fig_dir, "10-top_features_both.png"), combined, width = 12, height = 6, dpi = 300)