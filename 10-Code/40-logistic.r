# 40-logistic.r
# Project Step 4: supervised classification of "nitrogen" sentences
#
# INPUTS
#   00-Data/cue_lists.json
#   30-Outputs/20-Files/30-bert/10_cue_nitrogen_sentences_labeled.json
# OUTPUTS
#   30-Outputs/20-Files/40-logit/  40-46 tables (.json / .md)
#   30-Outputs/10-Figures/40-logit/ 40_top_features.png, 41_remaining_probs.png

library(jsonlite)
library(quanteda)
library(glmnet)
library(ggplot2)
library(knitr)

# ---- 0. Paths and settings ----------------------------------------------
# Project folder = one level above this script (works on any computer).
# Rscript: found from the script's own path. RStudio "Source": uses the working
# directory, so set it to the project folder first (Session > Set Working Directory).
script_arg   <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
PROJECT_ROOT <- if (length(script_arg)) normalizePath(file.path(dirname(script_arg), ".."), winslash = "/") else getwd()
if (!dir.exists(file.path(PROJECT_ROOT, "00-Data"))) {
  stop("Can't find 00-Data in ", PROJECT_ROOT, ". Run from the project folder.")
}
IN_PATH  <- file.path(PROJECT_ROOT, "30-Outputs/20-Files/30-bert/10_cue_nitrogen_sentences_labeled.json")
CUE_PATH <- file.path(PROJECT_ROOT, "00-Data/cue_lists.json")
OUT_DIR  <- file.path(PROJECT_ROOT, "30-Outputs/20-Files/40-logit")
FIG_DIR  <- file.path(PROJECT_ROOT, "30-Outputs/10-Figures/40-logit")
source(file.path(PROJECT_ROOT, "10-Code/05-text_cleaning.R"))
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)

# stop early with a clear message if an input is missing
if (!file.exists(IN_PATH))  stop("Missing input: ", IN_PATH, "\nRun 30-BERT/step0_cue_labels.py first.")
if (!file.exists(CUE_PATH)) stop("Missing input: ", CUE_PATH)

# There are 35 management sentences. To keep things balanced we selected 35 ecological sentences at random.
# a change in SEED results in a different set of selected 35 ecological sentencts
SEED    <- 685
N_FOLDS <- 5
TOP_N   <- 15
LAMBDAS <- exp(seq(log(10), log(1e-4), length.out = 100))   # strong -> almost no penalty
LEVELS  <- c("ecological", "management")          # 2nd level = what glmnet predicts
COLORS  <- c(ecological = "#257de0", management = "#f47230")

save_json <- function(x, name) {
  write_json(x, file.path(OUT_DIR, name), pretty = TRUE, auto_unbox = TRUE, digits = 4)
}
save_md <- function(df, name, digits = 3) {
  writeLines(kable(df, format = "pipe", digits = digits, row.names = FALSE),
             file.path(OUT_DIR, name))
}
short <- function(s, n = 160) ifelse(nchar(s) > n, paste0(substr(s, 1, n), "..."), s)

# ---- 1. Load and balance ------------------------------------------------
d <- fromJSON(IN_PATH)
d <- d[, c("sent_id", "doc_id", "sentence", "cue_label")]

set.seed(SEED)
mgmt_ids <- d$sent_id[d$cue_label == "management"]
eco_ids  <- sample(d$sent_id[d$cue_label == "ecological"], length(mgmt_ids))  # no replacement

train <- d[d$sent_id %in% c(eco_ids, mgmt_ids), ]   # keeps original order
y <- factor(train$cue_label, levels = LEVELS)

apply_set <- d[!d$sent_id %in% train$sent_id, ]
apply_set$group <- ifelse(apply_set$cue_label == "ecological",
                          "ecological (not sampled)", apply_set$cue_label)

# folds by abstract: every sentence from one abstract lands in the same fold
# stratified by abstract: sort abstracts by their main label (random order within
# each label), then deal them into folds 1,2,3,4,5,1,2,... like cards
doc_label <- tapply(train$cue_label, train$doc_id, function(v) names(which.max(table(v))))
docs <- names(doc_label)[order(doc_label, runif(length(doc_label)))]
doc_fold <- setNames(rep(seq_len(N_FOLDS), length.out = length(docs)), docs)
train$fold <- unname(doc_fold[train$doc_id])

print(table(fold = train$fold, label = train$cue_label))
save_json(train[, c("sent_id", "doc_id", "cue_label", "fold")], "40_train_sample.json")

# ---- 2. Tokens (same cleaning as Step 1) --------------------------------
cues <- fromJSON(CUE_PATH)
all_cues    <- tolower(c(cues$ecological, cues$management, cues$management_phrases))
cue_phrases <- all_cues[grepl(" ", all_cues)]
cue_words   <- all_cues[!grepl(" ", all_cues)]

# same matching rule as glob_to_regex() in step0_cue_labels.py,
# so "fix*" also catches hyphenated tokens like "n-fixing"
glob_to_regex <- function(globs) {
  esc  <- gsub("([.|()^${}+?\\[\\]\\\\])", "\\\\\\1", globs)
  core <- gsub("*", "\\w*", esc, fixed = TRUE)
  end  <- ifelse(endsWith(globs, "*"), "", "($|\\W)")
  paste0("(^|\\W)", core, end)
}

LEAK <- c("nitrogen")

make_tokens <- function(remove_cues) {
  toks <- corpus(d[, c("sent_id", "sentence")],
                 docid_field = "sent_id", text_field = "sentence") |>
    clean_tokens()
  if (remove_cues) {
    if (length(cue_phrases)) toks <- tokens_remove(toks, phrase(cue_phrases))
    toks <- tokens_remove(toks, glob_to_regex(cue_words), valuetype = "regex")
  }
  toks |>
    tokens_remove(glob_to_regex(LEAK), valuetype = "regex") |>
    tokens_select(min_nchar = 2)   # same as Step 1: drops the "n" in "kg n ha-1"
}

toks_clean <- make_tokens(remove_cues = TRUE)
toks_cues  <- make_tokens(remove_cues = FALSE)

# ---- 3. TF-IDF features (vocabulary + idf from the 70 training sentences) --
build_x <- function(toks) {
  stems  <- tokens_wordstem(toks, language = "en")
  dfm_tr <- dfm(tokens_subset(stems, docnames(stems) %in% train$sent_id)) |>
    dfm_trim(min_docfreq = 2, docfreq_type = "count")
  stopifnot(identical(docnames(dfm_tr), train$sent_id))

  idf   <- log10(ndoc(dfm_tr) / docfreq(dfm_tr))
  x_tr  <- dfm_weight(dfm_tr, weights = idf)
  x_new <- dfm(tokens_subset(stems, docnames(stems) %in% apply_set$sent_id)) |>
    dfm_match(featnames(dfm_tr)) |>
    dfm_weight(weights = idf)
  list(train = as(x_tr, "dgCMatrix"), new = as(x_new, "dgCMatrix"))
}

x_clean <- build_x(toks_clean)
x_cues  <- build_x(toks_cues)

# ---- 4. Cross-validated logistic regression -----------------------------
fit_cv <- function(x, alpha) {
  set.seed(SEED)
  cv <- cv.glmnet(x, y, family = "binomial", alpha = alpha,
                  foldid = train$fold, type.measure = "deviance",
                  lambda = LAMBDAS,
                  keep = TRUE, standardize = FALSE)
  i <- which(cv$lambda == cv$lambda.min)
  cat(sprintf("alpha = %g: lambda.min = %.2g (step %d of %d)\n",
              alpha, cv$lambda.min, i, length(cv$lambda)))
  p <- cv$fit.preval[, i]                            # out-of-fold predictions
  if (any(p < 0 | p > 1, na.rm = TRUE)) p <- plogis(p)
  b <- as.matrix(coef(cv, s = "lambda.min"))[-1, 1]  # drop intercept
  list(cv = cv, prob = p, coef = b)
}

score <- function(prob, truth = y) {
  pred <- factor(ifelse(prob >= 0.5, "management", "ecological"), levels = LEVELS)
  cm   <- table(cue_label = truth, predicted = pred)
  per  <- sapply(LEVELS, function(k) {
    tp <- cm[k, k]; prec <- tp / sum(cm[, k]); rec <- tp / sum(cm[k, ])
    c(precision = prec, recall = rec, f1 = 2 * prec * rec / (prec + rec))
  })
  list(cm = cm, per = per, pred = pred,
       accuracy = mean(pred == truth), macro_f1 = mean(per["f1", ], na.rm = TRUE))
}

runs <- list(
  "L2, cues removed (main)"       = fit_cv(x_clean$train, alpha = 0),
  "L1, cues removed"              = fit_cv(x_clean$train, alpha = 1),
  "L2, cues kept (leakage check)" = fit_cv(x_cues$train,  alpha = 0)
)

comparison <- do.call(rbind, lapply(names(runs), function(nm) {
  r <- runs[[nm]]; s <- score(r$prob)
  data.frame(model = nm, features = length(r$coef), nonzero = sum(r$coef != 0),
             accuracy = s$accuracy,
             f1_ecological = s$per["f1", "ecological"],
             f1_management = s$per["f1", "management"],
             macro_f1 = s$macro_f1)
}))
comparison <- rbind(
  data.frame(model = "Baseline (always ecological)", features = NA, nonzero = NA,
             accuracy = 0.5, f1_ecological = 2/3, f1_management = 0, macro_f1 = 1/3),
  comparison)
print(comparison)
save_json(comparison, "41_model_comparison.json")
save_md(comparison, "41_model_comparison.md")

# ---- 5. Main model: confusion matrix and per-class scores ---------------
main <- runs[["L2, cues removed (main)"]]
s    <- score(main$prob)

cm_df <- as.data.frame.matrix(s$cm)
cm_df <- cbind(`cue label \\ predicted` = rownames(cm_df), cm_df)
save_md(cm_df, "42_confusion_matrix.md")
save_md(data.frame(class = LEVELS, t(s$per)), "42_class_metrics.md")
print(s$cm)

# ---- 5b. Seed log (appends one row per run) -----------------------------
log_path <- file.path(OUT_DIR, "46_seed_log.csv")
log_row <- data.frame(
  run_time      = format(Sys.time(), "%Y-%m-%d %H:%M"),
  seed          = SEED,
  acc_l2        = round(comparison$accuracy[comparison$model == "L2, cues removed (main)"], 3),
  acc_l1        = round(comparison$accuracy[comparison$model == "L1, cues removed"], 3),
  l1_words      = comparison$nonzero[comparison$model == "L1, cues removed"],
  acc_cues_kept = round(comparison$accuracy[comparison$model == "L2, cues kept (leakage check)"], 3)
)
write.table(log_row, log_path, sep = ",", row.names = FALSE,
            col.names = !file.exists(log_path), append = file.exists(log_path))

# ---- 6. Features that drive classification ------------------------------
# most common unstemmed word for each stem, so "fertil" reads as "fertil (fertilizer)"
unstemmed <- tokens_subset(toks_clean, docnames(toks_clean) %in% train$sent_id)
wtab   <- table(unlist(as.list(unstemmed)))
lookup <- data.frame(word = names(wtab), n = as.integer(wtab))
lookup$stem <- char_wordstem(lookup$word, language = "en")
lookup <- lookup[order(-lookup$n), ]
lookup <- lookup[!duplicated(lookup$stem), ]
example <- setNames(lookup$word, lookup$stem)

b   <- sort(main$coef)
top <- rbind(
  data.frame(direction = "ecological", feature = names(head(b, TOP_N)), coef = unname(head(b, TOP_N))),
  data.frame(direction = "management", feature = names(tail(b, TOP_N)), coef = unname(tail(b, TOP_N)))
)
top$example <- unname(example[top$feature])
top$label <- ifelse(is.na(top$example) | top$example == top$feature,
                    top$feature, paste0(top$feature, " (", top$example, ")"))
save_json(top, "43_top_features_l2.json")
save_md(top[, c("direction", "label", "coef")], "43_top_features_l2.md")

l1 <- runs[["L1, cues removed"]]$coef
l1 <- l1[l1 != 0]
l1_df <- data.frame(feature = names(l1), coef = unname(l1),
                    direction = ifelse(l1 > 0, "management", "ecological"))
l1_df <- l1_df[order(l1_df$coef), ]
save_md(l1_df, "43_l1_selected.md")

top$label <- factor(top$label, levels = unique(top$label[order(top$coef)]))
p1 <- ggplot(top, aes(x = coef, y = label, fill = direction)) +
  geom_col(width = 0.7) +
  geom_vline(xintercept = 0, color = "grey40", linewidth = 0.4) +
  scale_fill_manual(values = COLORS, name = "Pushes toward") +
  labs(title = "Top L2 logistic regression coefficients (cue words removed)",
       subtitle = "Stem (most common word). Positive = management, negative = ecological",
       x = "Coefficient", y = NULL) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.major.y = element_blank(), legend.position = "top")
ggsave(file.path(FIG_DIR, "40_top_features.png"), p1, width = 8, height = 7, dpi = 300)

# ---- 7. Where it fails --------------------------------------------------
train$prob_management <- round(main$prob, 3)
train$predicted <- as.character(s$pred)
wrong <- train[train$predicted != train$cue_label,
               c("sent_id", "doc_id", "fold", "cue_label", "predicted", "prob_management", "sentence")]
wrong <- wrong[order(abs(wrong$prob_management - 0.5), decreasing = TRUE), ]  # most confident first
save_json(wrong, "44_misclassified.json")
wrong_md <- wrong; wrong_md$sentence <- short(wrong_md$sentence)
save_md(wrong_md[, c("sent_id", "cue_label", "predicted", "prob_management", "sentence")],
        "44_misclassified.md")

# ---- 8. Apply to the remaining 96 sentences -----------------------------
apply_set$prob_management <- round(as.numeric(
  predict(main$cv, newx = x_clean$new, s = "lambda.min", type = "response")), 3)
apply_set$predicted <- ifelse(apply_set$prob_management >= 0.5, "management", "ecological")
apply_set$uncertain <- abs(apply_set$prob_management - 0.5) < 0.1
save_json(apply_set, "45_predictions_remaining.json")

groups <- c("ecological (not sampled)", "mixed", "none")
summary_df <- do.call(rbind, lapply(groups, function(g) {
  a <- apply_set[apply_set$group == g, ]
  data.frame(group = g, n = nrow(a),
             mean_prob_management = mean(a$prob_management),
             pred_ecological = sum(a$predicted == "ecological"),
             pred_management = sum(a$predicted == "management"),
             uncertain_0.4_0.6 = sum(a$uncertain))
}))
print(summary_df)
save_md(summary_df, "45_prediction_summary.md")

apply_set$group <- factor(apply_set$group, levels = rev(groups))
set.seed(SEED)
p2 <- ggplot(apply_set, aes(x = prob_management, y = group, color = predicted)) +
  annotate("rect", xmin = 0.4, xmax = 0.6, ymin = -Inf, ymax = Inf, fill = "grey92") +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = "grey40") +
  geom_jitter(height = 0.18, width = 0, size = 2.6, alpha = 0.85) +
  scale_color_manual(values = COLORS, name = "Predicted") +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  labs(title = "Predicted P(management) for sentences not used in training",
       subtitle = "Grey band = uncertain (0.4 to 0.6)",
       x = "Predicted probability of management", y = NULL) +
  theme_minimal(base_size = 11) + theme(legend.position = "top")
ggsave(file.path(FIG_DIR, "41_remaining_probs.png"), p2, width = 8, height = 4.5, dpi = 300)

cat("Saved tables to", OUT_DIR, "\nSaved figures to", FIG_DIR, "\n")