# IDS570_Final-Project

see `SETUP.md` to reproduce the analysis.

## Step 0 — Literature Review

Write a **1-page literature review** using **3–5 sources**. Use Ehrmann et al., “Named Entity Recognition and Classification in Historical Documents” (Section 2.3) as a good example of a short
literature review.

The goal is to demonstrate that you understand how NLP methods approach meaning, especially in historical or complex texts. Select a secondary

> what does "select a secondary" mean?

## Step 1 — Concept and Data Preparation:

**conceptual keyword:** nitrogen

**unit of analysis:** sentence

### Methods

I had Claude expand abbreviations within abstracts. The rules for this was that an abbreviation could only be expanded if it was defined in earlier in **that** abstract. Meaning abbreviations were to be forgotten after every abstract. This means that if an abstract said "nitrogen (N)" and then used "N" later in the abstract, that use of "N" would be expanded to "nitrogen". I also had Claude remove the "(N)" as it would not add to this analysis.

### Results

**total number of occurrences:** 214 instances in 45 abstracts

**distribution**
| Instances of "nitrogen" in a single abstract | Number of abstracts |
|---------------------------------------------:|--------------------:|
| 0 | 43 |
| 1 | 16 |
| 2 | 0 |
| 3 | 3 |
| 4 | 6 |
| 5 | 4 |
| 6 | 3 |
| 7 | 1 |
| 8 | 4 |
| 9 | 3 |
| 10 | 2 |
| 11 | 0 |
| 12 | 1 |
| 13 | 1 |
| 14 | 0 |
| 15 | 0 |
| 16 | 1 |

!(distribution across abstracts)[10-EDA/nitrogen_distribution.png]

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

**What initial patterns do you observe?**

*From Claude*

Write the "initial patterns" paragraph. This is a required written component. Points your results already support:
The distribution is skewed. 16 abstracts mention nitrogen once, and a handful mention it 10 or more times.
The top co-occurring words point to two settings: forests and fungi ("ectomycorrhizal", "fungi", "trees") versus farms ("hairy_vetch", "rye"). That split sets up your ecological vs. management labels.
"carbon" is the fourth most frequent word, so nitrogen is usually discussed alongside carbon.

*From Claude*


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


## Step 2 — Named Entity Recognition (spaCy)

For this section I will look into how "nitrogen" is researched in different location (focus on uptake, fertilizers, etc.). This will likely be highly related to the person doing the research, but researchers collaborate with others in different parts of the world and move so I think this is more interesting.

### Required Outputs

- frequency table of named entities (PERSON, GPE, ORG, etc.) 



- examples showing co-occurrence between your concept and entities 



### Interpretation

The two places with the highest mention of "nitrogen" in this corpus are Japan (34 uses across 8 abstracts) and China (13 uses across 2 abstracts). In Japan, references to nitrogen are often in sentences associated with research and management on dairy farms, rice paddies, and with cover crops. 

> Therefore, this study aimed to evaluate the nitrogen surplus and use efficiency, focusing mainly on the community-based dairy farming system, as described above.

In China, nitrogen is often associated with it's ecological role as a limiting nutrient.

> Nitrogen is one of the most common limiting nutrients for primary production in terrestrial ecosystems.

Other notable mentions include the Norwegian Ossekampen grassland experiment on nigrogen-cycling genes and lead-contaminated soils in Kabwe, Africa.

| Region | Sentences | Ecological | Management | Mixed | No cue |
|-------:|----------:|-----------:|-----------:|------:|-------:|
| Japan | 34 | 9 | 17 | 4 | 4 |
| China | 13 | 8 | 1 | 0 | 4 |
| Netherlands | 5 | 3 | 0 | 2 | 0 |
| Zambia | 4 | 1 | 1 | 1 | 1 | 
| Africa (region) | 4 | 1 | 0 | 1 | 2 | 
| No place named | 106 | 45 | 16 | 24 | 21 |

*Limitations* 

Many tokens were mis-identified as places. Most of them were types of bacteria.

Other NER attribbutes were misslabeled. Examples include:

| Term | Label | What it actually is |
|-----:|------:|--------------------:|
| ectomycorrhizal fungi | PERSON | type of fungi |
| Andosol | PERSON/DATE | soil from volcanic ash |
| 16S rRNA region | DATE | gene |
| K+/Ca2+/Mg2+ | DATE | cations |
| more than 400 million years | MONEY | DATE |
| mycorrhizal fungi | PERSON | type of fungi |
| https://github | TIME | portion of a URL |

(It's actually quite funny to me. I recommend looking through `30-Outputs/20-Files/corpus_entity_counts.json`)

The counts for abstracts that contain "nitrogen are found in `30-Outputs/20-Files/nitrogen_entity_counts.json`.  

There are 905 entities across all abstracts, with 164 in abstracts with the "nitrogen" label.

## Step 3 — Contextual Meaning with BERT 

We are using BERY to analyze the contextual variation of the concept of nitrogen using SciBERT, k-means clustering and the associated PCA plot.

### Methods

We use the similarity comparison analyzing TF-IDF, BERT, and sciBERT (BERT that has been trained in the science domain).

### Required Outputs

The k-means score suggested that k=2 is the best choice. There is not a clear distinction between the two clusters on the PCA plot. Furthermore, there does not appear to be any clustering of the cue labels. Additionally, the cosine similarity between the average ecological and management vectors is 0.99!

While the plots do not provide a strong indication of two cluster, the clusters do have their own characteric usage of nitrogen.

**Cluster 0:**

Nitrogen is used in relation to cycles and processes.

Sentence: Therefore, the biculture may change the nitrogen release pattern from both hairy vetch and rye, with the cover crops releasing high amounts of nitrogen in both the early and late periods of tomato cultivation.

**Cluster 1:**

Nitrogen is a component of the soil. Nitrogen is often mentioned alongside other elements such as carbon.

Sentence: We found that inorganic-nitrogen, total carbon and nitrogen, and soil pH were positively correlated to the nitrification potential.

### Interpretation

- Do you observe distinct meanings?



- How do you interpret the differences between contexts?


## Step 4 — Supervised Classification (Logistic Regression) 

You must build a classifier to distinguish between at least two meanings or uses of your concept.

### Required steps: 

1.	Label a subset of examples using the “weak” labelling we covered in class (label at least 50 examples, and no fewer than 25 per category. Students who want stronger results may consider manual labelling) 
2.	Train a logistic regression model
3.	Evaluate performance 
4.	Apply model to remaining data 

### Interpretation: 
-	How well does the model distinguish meanings? 
-	What features seem to drive classification? 
-	Where does the model fail? 

## Step 5 — Synthesis 

This is the most important part of the project. 

You must develop a central claim that integrates: 

-   NER results 
-	BERT-based analysis 
-	classification results 
-	close reading 

### Core question: 

What meanings of this concept exist in your corpus, and how are they structured?
