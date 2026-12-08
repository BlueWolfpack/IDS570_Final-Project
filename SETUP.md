# spaCy

Once the venv has been created run 

```bash
python -m spacy download en_core_web_sm
```

## R setup

R scripts: `10-Code/10-TF-IDF.r`, `10-Code/40-logistic.r`
(both load shared cleaning settings from `10-Code/05-text_cleaning.R`).

Tested with R 4.6.1.

### Install R packages (one time)

```bash
Rscript -e 'install.packages(c("quanteda", "quanteda.textstats", "jsonlite", "dplyr", "tibble", "readr", "stringr", "ggplot2", "patchwork", "glmnet", "knitr"), repos = "https://cloud.r-project.org")'
```

Or run `install.packages(...)` with the same list in the RStudio console.

### Running R from Git Bash (Windows)

The R installer doesn't add R to Git Bash's PATH. Add it once
(replace the version with your folder under `C:/Program Files/R/`):

```bash
echo 'export PATH="$PATH:/c/Program Files/R/R-4.6.1/bin"' >> ~/.bashrc
source ~/.bashrc
Rscript --version
```

Then run scripts from the project root, e.g.

```bash
bash "10-Code/00-run_all.sh"
```