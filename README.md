# IDS570_Final-Project

## Step 0 — Literature Review

Write a **1-page literature review** using **3–5 sources**. Use Ehrmann et al., “Named Entity Recognition and Classification in Historical Documents” (Section 2.3) as a good example of a short
literature review.

The goal is to demonstrate that you understand how NLP methods approach meaning, especially in historical or complex texts. Select a secondary

> what does "select a secondary" mean?

## Step 1 — Concept and Data Preparation:

- Select a **conceptual keyword**
- Extract all occurrences across your corpus
- Define your unit of analysis (sentence, paragraph, or a window of ± 2 sentences around a key term, …)

Required:
- total number of occurrences
- distribution across documents

**Written component:**

What initial patterns do you observe?

**top features of the DFM** (no stemming)
| Rank | Feature | Frequency |
|-----:|---------|----------:|
| 1 | soil | 118 |
| 2 | microbial | 47 |
| 3 | soils | 35 |
| 4 | carbon | 34 |
| 5 | hairy_vetch | 22 |
| 6 | organic | 21 |
| 7 | community | 21 |
| 8 | ectomycorrhizal | 21 |
| 9 | mycorrhizal | 19 |
| 10 | fungi | 17 |
| 11 | rye | 16 |
| 12 | abundance | 15 |
| 13 | inorganic | 14 |
| 14 | higher | 14 |
| 15 | ph | 14 |
| 16 | microbes | 13 |
| 17 | nitrate | 13 |
| 18 | plant | 13 |
| 19 | trees | 13 |
| 20 | effects | 12 |
| 21 | forests | 12 |
| 22 | matter | 11 |
| 23 | not | 11 |
| 24 | communities | 11 |
| 25 | forest | 11 |

**top features of the DFM** (stemmed)
| Rank | Stemmed feature | Frequency |
|-----:|-----------------|----------:|
| 1 | soil | 153 |
| 2 | microbi | 47 |
| 3 | carbon | 34 |
| 4 | communiti | 32 |
| 5 | abund | 25 |
| 6 | plant | 23 |
| 7 | effect | 23 |
| 8 | forest | 23 |
| 9 | hairy_vetch | 22 |
| 10 | organ | 21 |
| 11 | ectomycorrhiz | 21 |
| 12 | differ | 19 |
| 13 | relat | 19 |
| 14 | mycorrhiz | 19 |
| 15 | fungi | 17 |
| 16 | increas | 17 |
| 17 | tree | 17 |
| 18 | rye | 16 |
| 19 | result | 15 |
| 20 | microb | 14 |
| 21 | inorgan | 14 |
| 22 | higher | 14 |
| 23 | ph | 14 |
| 24 | nitrat | 13 |
| 25 | gene | 13 |

**Plots of the top features**
![Stemmed and Unstemmed feature bar plot](30-Figures/10-top_features_both.png)

### Interpretation

The keyword, nitrogen, is most commonly seen with "soil*". This is likely due to the fact that I selected a corpus that focused on plant research and plants get their nitrogen from the soil. It is also common to see nitrogen be used in the context of organisms, as seen by the fact that both lists contain microbi*, plant*, communiti*, and bacteri*, which is likely also due to the nature of the corpus and would not necessarily apply to other corpi (what's the plural of corpus?) that include nitrogen. Another usage of nitrogen is in relation to other chemical elements/compounds. Carbon is rated highly in both DFMs, as well as pH, N2O and nitrat*. 

| Mentions of "nitrogen" | Number of abstracts |
|-----------------------:|--------------------:|
| 0 | 43 |
| 1 | 16 |
| 3 | 3 |
| 4 | 6 |
| 5 | 4 |
| 6 | 3 |
| 7 | 1 |
| 8 | 4 |
| 9 | 3 |
| 10 | 2 |
| 12 | 1 |
| 13 | 1 |
| 16 | 1 |
| **Total** | **45/88 abstracts, 214 mentions** |

