# slang-or-not

Course project for CS4765/6765 Natural Language Processing (Fall 2026).

Given a short text and a target word that has both a slang and a standard meaning, we predict whether the word is used as **slang** or **not slang** in that text.

- "the soup is **salty**" → not slang
- "she was **salty** after losing" → slang

We use the [SlangTrack dataset](https://github.com/SlangTrack/SlangTrack-ST-/) (Aloraini et al., 2026): 4,416 labelled passages covering 10 target words (see [Data](#data)).

We compare four models:

| Model | What it uses |
| --- | --- |
| Baseline 0 | Nothing: always predicts the most common label (non-slang) |
| Baseline 1 | Word counts (TF-IDF) + logistic regression |
| Model 1 | DistilBERT's vector for **the target word** in context + logistic regression (our main approach) |
| Model 2 | DistilBERT's average vector for **the whole passage** + logistic regression |

DistilBERT is used frozen: it is not trained, it only turns text into vectors.


## Workflow

<img width="2377" height="577" alt="Untitled-2026-03-15-1813" src="https://github.com/user-attachments/assets/46d3a765-e95e-4577-9d99-752c117de21a" />

## Setup

You can run the project on the FCS lab computers (option 1) or on your own machine (option 2).

### Option 1: FCS lab computers

The course provides a ready-made environment, so you don't need to install anything.

1. Log in to an FCS lab computer, either [remotely](https://www.cs.unb.ca/help/remote-lab-gui-access.shtml) or in a lab room (e.g., GC112, ITD414/415) when no other course is using it.
2. Launch the NLP VM: **Applications → FCS VMs → NLP VM**.
3. In the NLP VM, open a terminal and activate the course environment:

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

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try activating again. In Command Prompt, activate with `nlpfall2026venv\Scripts\activate.bat` instead.

To activate the environment again later, run the activate command from inside the project folder.

### Data

The dataset is included in `data/raw/`, so no download is needed. It comes from the [SlangTrack GitHub repository](https://github.com/SlangTrack/SlangTrack-ST-/), whose licence allows sharing it for research and development purposes. We use only the 4,416 CCOHA instances, because the public release omits the text of the tweets (confirmed with our instructor).

Content warning: some target words (e.g. *mammy*, *BMW*, *brownie*, *cucumber*) have offensive slang senses, so some passages are offensive.

## How to run

With the environment activated, run this one command from the project folder:

```bash
python src/run_all.py
```

It runs everything from scratch and saves the results in `results/`:

- `results/scores.csv`: test scores of every model in both experiments
- `results/timing.csv`: seconds taken by each step, and the device used

The first run downloads DistilBERT (about 250 MB), so it needs an internet connection.

**Run time:** about 45 seconds on an Apple Silicon Mac (GPU). Well under the 1-hour limit.

### Notebook

`notebooks/slang_or_not.ipynb` runs the same steps with explanations and saved outputs. It imports the code from `src/`, so it gives the same results. Open it with the course environment and run the cells from top to bottom.

### What each file does

You can also run the steps one by one, in this order:

| Command | What it does |
| --- | --- |
| `python src/split_data.py` | Makes the fixed 70/15/15 train/dev/test split (already saved in `data/train_dev_test/`) |
| `python src/baselines.py` | Experiment 1 for Baseline 0 and Baseline 1 |
| `python src/embed.py` | Runs DistilBERT once and saves the vectors in `cache/` |
| `python src/classify.py` | Experiment 1 for Model 1 and Model 2 (needs `embed.py` first) |
| `python src/heldout_words.py` | Experiment 2 for all four models (needs `embed.py` first) |

Helper files (not run directly): `load_data.py` (loading the data), `evaluate.py` (scores), `find_target_word.py` (finds the target word in a passage). `inspect_data.py` prints a summary of the dataset.

## Results

Test-set scores from `results/scores.csv`. Macro-F1 is our main metric, because only 17% of passages are slang.

**Experiment 1: all 10 words** (663 test passages)

| Model | Macro-F1 | Accuracy | Slang F1 |
| --- | --- | --- | --- |
| Baseline 0 | 0.454 | 0.831 | 0.000 |
| Baseline 1 | 0.594 | 0.813 | 0.295 |
| Model 1 (target word) | **0.781** | **0.893** | **0.624** |
| Model 2 (whole text) | 0.697 | 0.784 | 0.534 |

**Experiment 2: held-out words** (trained without *rodent* and *salty*, tested on all 547 of their passages)

| Model | Macro-F1 | Accuracy | Slang F1 |
| --- | --- | --- | --- |
| Baseline 0 | 0.437 | **0.777** | 0.000 |
| Baseline 1 | 0.524 | 0.762 | 0.188 |
| Model 1 (target word) | **0.648** | 0.687 | **0.532** |
| Model 2 (whole text) | 0.621 | 0.706 | 0.443 |

Model 1 is the best in both experiments: using the target word's own vector works better than averaging the whole passage.

## Notes on our choices

- **Data:** only the 4,416 CCOHA passages have text (see [Data](#data)).
- **Split:** the dataset has no official split, so we made our own: 70% train, 15% dev, 15% test, stratified by target word and label, with seed 42. Our results are therefore not directly comparable with the SlangTrack paper, which also used the tweets.
- **Tuning:** settings are chosen on the dev set; the test set is used once per model.
- **Held-out words:** *rodent* and *salty* (122 slang passages together). *Climber* has only 24 slang passages with text, too few to test on.
