# slang-or-not

Course project for CS4765/6765 Natural Language Processing (Fall 2026).  
Team: Saran Chotsuwan, Kristyn Le

Given a short text and a target word that has both a slang and a standard meaning, we predict whether the word is used as **slang** or **non-slang** in that text.

- *"the soup is **salty**"* → non-slang
- *"she was **salty** after losing"* → slang

We use the [SlangTrack dataset](https://github.com/SlangTrack/SlangTrack-ST-/) (Aloraini et al., 2026): 4,416 labelled CCOHA passages covering 10 target words (see [Data](#data)).

We compare four models:

| Model | What it uses |
| --- | --- |
| Baseline 0 | Most-frequent class (`DummyClassifier`): always predicts `non-slang` |
| Baseline 1 | TF-IDF (unigrams + bigrams) + logistic regression |
| Model 1 | Frozen DistilBERT vector for **the target word** in context + logistic regression (main approach) |
| Model 2 | Frozen DistilBERT average vector for **the whole passage** + logistic regression |

DistilBERT is used frozen: it is not trained, it only turns text into contextual vectors.

## Workflow

<img width="1163" height="306" alt="image" src="https://github.com/user-attachments/assets/e000dfe4-0b7e-4b4f-9a5f-b102814ba127" />

## Project structure

```text
slang-or-not/
├── src/
│   ├── data_utils.py       # load CSV, 70/15/15 split, evaluation metrics
│   ├── embeddings.py       # find target word + extract frozen DistilBERT vectors
│   └── models.py           # Baseline 0, Baseline 1, Model 1, Model 2
├── notebooks/
│   └── slang_or_not.ipynb  # runs Experiment 1 & Experiment 2 end-to-end
├── docs/
│   └── PROJECT_GUIDE.md    # project overview, model details, and glossary
├── data/
│   ├── raw/                # SlangTrack CSV (included, no download needed)
│   └── train_dev_test/     # fixed stratified split (seed 42)
└── results/
    └── scores.csv          # test scores saved by the notebook
```

## Setup

You can run the project on the FCS lab computers (Option 1) or on your own machine (Option 2).

### Option 1: FCS lab computers

The course provides a ready-made environment, so you don't need to install anything.

1. Log in to an FCS lab computer, either [remotely](https://www.cs.unb.ca/help/remote-lab-gui-access.shtml) or in a lab room.
2. Launch the NLP VM: **Applications → FCS VMs → NLP VM**.
3. Open a terminal and activate the course environment:

   ```bash
   source nlpfall2026venv/bin/activate
   ```

4. Clone this repository and move into it:

   ```bash
   git clone https://github.com/schotsuw/slang-or-not.git
   cd slang-or-not
   ```

### Option 2: Your own machine

Requires Python 3.13.

**macOS / Linux**

```bash
git clone https://github.com/schotsuw/slang-or-not.git
cd slang-or-not
python3 -m venv nlpfall2026venv
source nlpfall2026venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/schotsuw/slang-or-not.git
cd slang-or-not
py -3.13 -m venv nlpfall2026venv
nlpfall2026venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Data

The dataset is included in `data/raw/`, so no download is needed. It comes from the [SlangTrack GitHub repository](https://github.com/SlangTrack/SlangTrack-ST-/), whose licence allows sharing it for research and development purposes. We use only the 4,416 CCOHA passages, because the public release omits the text of the tweets (confirmed with our instructor).

*Content warning: some target words (e.g., mammy, BMW, brownie, cucumber) have offensive slang senses, so some passages are offensive.*

## How to run

With the course environment activated, launch Jupyter and run `notebooks/slang_or_not.ipynb` from top to bottom:

```bash
jupyter notebook notebooks/slang_or_not.ipynb
```

Or run it non-interactively from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/slang_or_not.ipynb
```

The first run downloads DistilBERT (~250 MB), so it needs an internet connection.

**Run time:** about 1 minute on an Apple Silicon Mac (GPU), or a few minutes on CPU — well under the 1-hour limit.

## Results

Test-set scores from `results/scores.csv`. Macro-F1 is our main metric because only 17% of passages are slang.

**Experiment 1: all 10 words** (663 test passages)

| Model | Macro-P | Macro-R | Macro-F1 | Accuracy | Slang F1 |
| --- | --- | --- | --- | --- | --- |
| Baseline 0 | 0.416 | 0.500 | 0.454 | 0.831 | 0.000 |
| Baseline 1 | 0.631 | 0.582 | 0.594 | 0.813 | 0.295 |
| Model 1 (target word) | **0.838** | 0.747 | **0.781** | **0.893** | **0.624** |
| Model 2 (whole passage) | 0.678 | **0.764** | 0.697 | 0.784 | 0.534 |

**Experiment 2: held-out words** (trained without *Rodent* and *Salty*, tested on all 547 of their passages)

| Model | Macro-P | Macro-R | Macro-F1 | Accuracy | Slang F1 |
| --- | --- | --- | --- | --- | --- |
| Baseline 0 | 0.388 | 0.500 | 0.437 | **0.777** | 0.000 |
| Baseline 1 | 0.592 | 0.534 | 0.524 | 0.762 | 0.188 |
| Model 1 (target word) | **0.658** | **0.726** | **0.648** | 0.687 | **0.532** |
| Model 2 (whole passage) | 0.614 | 0.640 | 0.620 | 0.704 | 0.441 |

Model 1 is the best in both experiments: using the target word's own contextual vector works better than averaging the whole passage.

## Notes on our choices

- **Data:** only the 4,416 CCOHA passages have text (see [Data](#data)).
- **Split:** the dataset has no official split, so we made our own: 70% train, 15% dev, 15% test, stratified by target word and label, with seed 42. Published SlangTrack results (which also used tweets) serve as a reference point rather than a direct comparison.
- **Tuning:** Logistic Regression settings (`C` and `class_weight`) are chosen on the dev set; the test set is used once per model.
- **Held-out words:** *Rodent* and *Salty* (122 slang passages together). *Climber* has only 24 slang passages with text, too few to test on.
