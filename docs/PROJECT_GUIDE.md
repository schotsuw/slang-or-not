# Project Guide: Slang or Not?

**Detecting Slang Senses with Target-Word DistilBERT Embeddings**  
CS4765/6765 Natural Language Processing, Fall 2026 · Saran Chotsuwan, Kristyn Le

---

## 1. Problem Overview

Many English words have both a standard meaning and a slang meaning. You need the surrounding context to tell which sense is being used:

| Sentence | Target word | Meaning in context | Label |
| --- | --- | --- | --- |
| The soup is too **salty**. | salty | tastes of salt | `non-slang` |
| She is still **salty** about losing. | salty | bitter, annoyed | `slang` |
| A **rodent** got into the kitchen. | rodent | the animal | `non-slang` |
| Don't trust him, he is a total **rodent**. | rodent | untrustworthy person | `slang` |

- **Task:** Binary classification (`slang` vs. `non-slang`), a form of word sense disambiguation.
- **Input:** A passage and a target word in that passage.
- **Output:** `slang` or `non-slang`.
- **Motivation:** NLP models often read slang literally, which causes mistakes in content moderation, sentiment analysis, and machine translation, especially for newer slang (Ishita and Mamidi, 2025).

---

## 2. Dataset and Splits

We use the **SlangTrack** dataset (Aloraini et al., 2026), covering 10 target words (`BMW`, `Brownie`, `Chronic`, `Climber`, `Cucumber`, `Eat`, `Germ`, `Mammy`, `Rodent`, `Salty`).

- **4,416 CCOHA passages:** The public CSV has 12,712 rows, but all 8,296 Twitter rows have empty text (tweet IDs only). After confirming with our instructor, we use the 4,416 CCOHA book and magazine passages (1980-2010) that include text.
- **Class imbalance:** 3,660 `non-slang` (83%) vs. 756 `slang` (17%). Because the classes are imbalanced, we use **macro-averaged F1** as our main metric instead of accuracy.
- **Train / dev / test split:** SlangTrack does not ship with an official split, so `src/data_utils.py` creates a fixed **70% / 15% / 15%** split (3,091 train / 662 dev / 663 test), stratified by `(target word, label)` with `random_state=42`.
- *Content warning:* Some target words (*mammy*, *BMW*, *brownie*, *cucumber*) have offensive slang senses in the dataset.

---

## 3. Models

Every model is trained on `train`, tuned on `dev` (for `C` and `class_weight`), and evaluated once on `test`.

<img width="875" height="285" alt="image" src="https://github.com/user-attachments/assets/abcd5eef-5ac2-4ff6-8c69-5aacc8dd747b" />


| Model | Features | Purpose |
| --- | --- | --- |
| **Baseline 0** | None (`DummyClassifier`) | Majority-class floor; shows why accuracy alone is misleading |
| **Baseline 1** | TF-IDF (unigrams + bigrams) + logistic regression | Tests whether surface word counts are enough |
| **Model 2** | Frozen DistilBERT average of **all** tokens + `StandardScaler` + logistic regression | Whole-passage contextual embedding baseline |
| **Model 1 (Main)** | Frozen DistilBERT vector of **only the target word** + `StandardScaler` + logistic regression | Tests predicting from the target token's contextual embedding instead of the whole text |

### Inside Model 1 vs. Model 2 (`src/embeddings.py`)

<img width="1112" height="237" alt="image" src="https://github.com/user-attachments/assets/5607ec1a-c86b-495f-bffc-98ae239d3591" />


DistilBERT (`distilbert-base-uncased`) is kept **frozen** (not fine-tuned): it converts each passage into 768-dim contextual token vectors once (~50 seconds on a laptop GPU). Because DistilBERT reads the full passage via self-attention, *salty* gets a different vector in *"the soup is salty"* than in *"she is salty about losing"*.

1. Locate the target word's character span `(start, end)` with regex (`find_target_word`).
2. Tokenize with `return_offsets_mapping=True` to map character positions to WordPiece subword tokens.
3. Run frozen DistilBERT (`model.eval()`, `torch.no_grad()`).
4. **Model 1:** average only the token(s) overlapping `(start, end)`. **Model 2:** average all tokens except `[CLS]` and `[SEP]`.
5. Standardize features with `StandardScaler` (fit on `train` only) and train logistic regression.

---

## 4. Experiments and Results

<img width="876" height="216" alt="image" src="https://github.com/user-attachments/assets/a7bcbd36-3c96-4215-a011-3992714769b2" />


1. **Experiment 1 (All 10 words):** Train on `train` (3,091), tune on `dev` (662), test on `test` (663).
2. **Experiment 2 (Held-out words):** Remove all *Rodent* and *Salty* passages from `train` and `dev`, train on the other 8 words (2,709 train / 579 dev), and test on all **547** *Rodent* and *Salty* passages (122 slang). We chose *Rodent* and *Salty* over *Climber* because *Climber* only has 24 slang passages with text.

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

**Takeaways:**
- **Model 1 performs best in both experiments**, beating whole-passage averaging (**0.781 vs. 0.697** in Exp 1; **0.648 vs. 0.620** in Exp 2).
- **Contextual embeddings outperform TF-IDF** (0.781 vs. 0.594), and hold up much better on unseen target words (0.648 vs. 0.524).
- **Published reference:** The SlangTrack paper reports 0.80 macro-F1 for fine-tuned BERT-large on the full dataset including tweets. Since our split is CCOHA-only, published numbers are a reference point rather than a direct comparison.

---

## 5. Code Layout

| File | What it does |
| --- | --- |
| `src/data_utils.py` | Load CCOHA rows, create/load 70/15/15 split, compute and print evaluation metrics |
| `src/embeddings.py` | Locate target word (`find_target_word`) and extract frozen DistilBERT target and passage vectors |
| `src/models.py` | Train and tune Baseline 0, Baseline 1, Model 1, and Model 2 on dev, then evaluate on test |
| `notebooks/slang_or_not.ipynb` | Runs both experiments top to bottom and saves `results/scores.csv` |

---

## 6. Glossary

| Term | Meaning |
| --- | --- |
| **Contextual embedding** | A 768-dim token vector that changes depending on surrounding context |
| **Frozen model** | Pretrained weights are not updated; outputs are used directly as features |
| **TF-IDF** | Word counts weighted so rare, informative terms count more than common ones |
| **StandardScaler** | Rescales each feature dimension to mean 0 and std 1 (fit on `train` only) |
| **Macro-F1** | Unweighted average of `slang` F1 and `non-slang` F1 |
| **Held-out words** | Target words excluded from training/dev to test generalization to unseen words |

## References

- Aloraini, A. M., Batista-Navarro, R., Nenadic, G., and Schlegel, V. (2026). *The SlangTrack Dataset: Supporting the Detection of Words Used in Slang Senses.* LChange 2026. https://aclanthology.org/2026.lchange-1.1/
- Ishita and Mamidi, R. (2025). *The Evolution of Gen Alpha Slang: Linguistic Patterns and AI Translation Challenges.* ACL 2025 Student Research Workshop. https://aclanthology.org/2025.acl-srw.43/
