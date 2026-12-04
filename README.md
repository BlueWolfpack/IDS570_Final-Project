# IDS570_Final-Project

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

- Is the concept associated with specific people, institutions, or places? If you were focusing on, for example, ORG, what specific ORG’s are helpful in understanding your concept? 



- Do different entities correspond to different uses of the concept? 



- What are the limitations of NER in your corpus? 

