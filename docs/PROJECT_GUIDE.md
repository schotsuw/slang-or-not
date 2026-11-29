# Project Guide: Slang or Not?

**Detecting Slang Senses with Target-Word DistilBERT Embeddings**  
CS4765/6765 Natural Language Processing, Fall 2026 · Saran Chotsuwan, Kristyn Le

A single plain-language guide to what our project does, how the code works, and what we found.  
An editable diagram of the pipeline and models is also available in `docs/diagrams/project_pipeline.excalidraw` (open it at [excalidraw.com](https://excalidraw.com/)).

---

## 1. The Problem

Many English words have both a **standard (non-slang)** meaning and a **slang** meaning. Only the surrounding context tells you which sense is being used:

| Sentence | Target word | Meaning in context | Label |
| --- | --- | --- | --- |
| The soup is too **salty**. | salty | tastes of salt | `non-slang` |
| She is still **salty** about losing. | salty | bitter, annoyed | `slang` |
| A **rodent** got into the kitchen. | rodent | the animal | `non-slang` |
| Don't trust him, he is a total **rodent**. | rodent | untrustworthy person | `slang` |

- **Task:** Binary classification (a form of word sense disambiguation).
- **Input:** A passage and a pre-identified target word.
- **Output:** `slang` or `non-slang`.
- **Why it matters:** NLP models often interpret slang literally, causing errors in content moderation, sentiment analysis, and machine translation — especially as new slang emerges rapidly (Ishita and Mamidi, 2025).

---

## 2. Dataset & Split

We use the **SlangTrack** dataset (Aloraini et al., 2026), which covers 10 dual-sense target words (`BMW`, `Brownie`, `Chronic`, `Climber`, `Cucumber`, `Eat`, `Germ`, `Mammy`, `Rodent`, `Salty`).

- **4,416 CCOHA passages:** The public CSV lists 12,712 rows, but all 8,296 Twitter rows have empty text (tweet IDs only). Following confirmation with our instructor, we use the 4,416 book/magazine passages from CCOHA (1980–2010) that contain text.
- **Class imbalance:** 3,660 `non-slang` (83%) vs. 756 `slang` (17%). Because of this imbalance, **macro-averaged F1** is our primary metric rather than accuracy.
- **Train / dev / test split:** SlangTrack has no official split, so `src/data_utils.py` creates a fixed **70% / 15% / 15%** split (3,091 train / 662 dev / 663 test), stratified by `(target word, label)` with `random_state=42`.
- *Content warning:* Some target words (*mammy*, *BMW*, *brownie*, *cucumber*) have offensive slang senses in the source corpus.

---

## 3. Our Four Models

Every model follows the same `train` / `dev` / `test` workflow from Assignments 2 and 3 (settings tuned on `dev` only; evaluated once on `test`).

```mermaid
flowchart LR
    IN["Input Passage + Target Word<br/>e.g. 'she is still salty about losing' (salty)"]
    IN --> B0["Baseline 0<br/>Most-Frequent Class"]
    IN --> B1["Baseline 1<br/>TF-IDF (1-2 grams) + LR"]
    IN --> M2["Model 2<br/>DistilBERT Whole-Passage Avg + LR"]
    IN --> M1["Model 1 (Main)<br/>DistilBERT Target-Word Vector + LR"]

    B0 --> O0["Always 'non-slang'"]
    B1 --> O1["slang / non-slang"]
    M2 --> O2["slang / non-slang"]
    M1 --> O3["slang / non-slang"]
```

| Model | Features | Connection to Course / Proposal |
| --- | --- | --- |
| **Baseline 0** | None (`DummyClassifier`) | Floor baseline (from Assignment 2); shows why accuracy alone is misleading |
| **Baseline 1** | TF-IDF unigrams + bigrams + Logistic Regression | Exact classic text-classification baseline from Assignment 2 |
| **Model 2** | Frozen DistilBERT average of **all** token vectors + `StandardScaler` + Logistic Regression | Contextual version of Assignment 3's averaged GloVe embeddings |
| **Model 1 (Main)** | Frozen DistilBERT vector of **only the target word's** tokens + `StandardScaler` + Logistic Regression | Directly implements our instructor's proposal feedback: predict from the target token's contextual embedding instead of the whole text |

### How Model 1 works step-by-step (`src/embeddings.py`)

```mermaid
flowchart TB
    S1["1. Input passage + target word<br/>'she is still salty about losing' · target = 'salty'"]
    S2["2. Locate target word with regex (find_target_word)<br/>'salty' -> characters (13, 18)"]
    S3["3. Tokenize with DistilBERT (return_offsets_mapping=True)<br/>Find which subword token(s) overlap characters (13, 18)"]
    S4["4. Run frozen DistilBERT (no training)<br/>Outputs one 768-number contextual vector per token"]
    S5["5. Extract vector<br/>Model 1: average target word tokens | Model 2: average all tokens"]
    S6["6. StandardScaler + Logistic Regression (tuned on dev)<br/>Outputs 'slang' or 'non-slang'"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

DistilBERT is **frozen** (never fine-tuned): it only converts text into 768-dimensional contextual vectors once (~50 seconds on a laptop GPU). Because contextual embeddings depend on surrounding words, *salty* receives different vectors in *"the soup is salty"* vs. *"she is salty about losing"*.

---

## 4. Two Experiments & Results

1. **Experiment 1 (All 10 words):** Train on `train` (3,091), tune on `dev` (662), test on `test` (663). Answers whether DistilBERT beats TF-IDF and whether target-word embeddings (Model 1) beat whole-passage averaging (Model 2).
2. **Experiment 2 (Held-out words):** Remove all *Rodent* and *Salty* passages from `train` and `dev`, train on the other 8 words (2,709 train / 579 dev), and test on all **547** *Rodent* and *Salty* passages (122 slang). Tests generalization to unseen slang words. *(We chose Rodent + Salty instead of Climber because Climber has only 24 slang passages with text.)*

| Experiment | Model | Macro-P | Macro-R | Macro-F1 | Accuracy | Slang F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Experiment 1 | Baseline 0 | 0.416 | 0.500 | 0.454 | 0.831 | 0.000 |
| Experiment 1 | Baseline 1 | 0.631 | 0.582 | 0.594 | 0.813 | 0.295 |
| Experiment 1 | **Model 1 (target word)** | **0.838** | 0.747 | **0.781** | **0.893** | **0.624** |
| Experiment 1 | Model 2 (whole passage) | 0.678 | **0.764** | 0.697 | 0.784 | 0.534 |
| Experiment 2 | Baseline 0 | 0.388 | 0.500 | 0.437 | **0.777** | 0.000 |
| Experiment 2 | Baseline 1 | 0.592 | 0.534 | 0.524 | 0.762 | 0.188 |
| Experiment 2 | **Model 1 (target word)** | **0.658** | **0.726** | **0.648** | 0.687 | **0.532** |
| Experiment 2 | Model 2 (whole passage) | 0.614 | 0.640 | 0.620 | 0.704 | 0.441 |

**Key findings:**
- **Model 1 wins both experiments**, confirming that focusing on the target word's contextual vector outperforms averaging the entire passage (**0.781 vs. 0.697** in Exp 1; **0.648 vs. 0.620** in Exp 2).
- **Contextual embeddings beat bag-of-words TF-IDF** (0.781 vs. 0.594), especially on unseen target words (0.648 vs. 0.524).
- **Published benchmark note:** The SlangTrack paper reports 0.80 macro-F1 for fine-tuned BERT-large on the full dataset *including tweets*. Because our dataset is CCOHA-only with our own split, published scores serve as a reference point rather than a direct comparison.

---

## 5. Code Layout

| File | Responsibility |
| --- | --- |
| `src/data_utils.py` | Load CCOHA rows, create/load 70/15/15 split, compute & print evaluation metrics |
| `src/embeddings.py` | Locate target word (`find_target_word`) and extract frozen DistilBERT target & passage vectors |
| `src/models.py` | Train & tune Baseline 0, Baseline 1, Model 1, and Model 2 on dev, then evaluate on test |
| `notebooks/slang_or_not.ipynb` | Main runnable notebook that executes both experiments top-to-bottom and saves `results/scores.csv` |

---

## 6. Quick Glossary

| Term | Plain-English Meaning |
| --- | --- |
| **Contextual embedding** | A vector (768 numbers) for a word that changes depending on its sentence |
| **Frozen model** | DistilBERT weights are not updated; we only read its output vectors |
| **TF-IDF** | Word counts weighted so rare, informative words count more than common words |
| **StandardScaler** | Rescales each embedding dimension to mean 0, std 1 (fit on `train` only) |
| **Macro-F1** | Average of `slang` F1 and `non-slang` F1 weighted equally (fair for imbalanced classes) |
| **Held-out words** | Target words excluded from training/dev to test generalization to unseen slang |

## References

- Aloraini, A. M., Batista-Navarro, R., Nenadic, G., and Schlegel, V. (2026). *The SlangTrack Dataset: Supporting the Detection of Words Used in Slang Senses.* LChange 2026. https://aclanthology.org/2026.lchange-1.1/
- Ishita and Mamidi, R. (2025). *The Evolution of Gen Alpha Slang: Linguistic Patterns and AI Translation Challenges.* ACL 2025 Student Research Workshop. https://aclanthology.org/2025.acl-srw.43/
