"""
Experiment 2: can a model detect slang in words it has NEVER seen in training?

We hold out two target words, rodent and salty:
    train and dev: the normal train / dev rows, but WITHOUT rodent and salty (8 words left)
    test:          EVERY rodent and salty passage, from train, dev and test (547 passages)
Then we run Baseline 0, Baseline 1, Model 1 and Model 2 exactly as in Experiment 1.

We hold out rodent and salty because together they have 122 slang passages to test on
(climber, our first choice, has only 24).

Run from the project root (after python src/embed.py):
    python src/heldout_words.py
"""

import numpy as np

from baselines import run_baseline_0, run_baseline_1
from classify import load_embeddings, run_embedding_model
from load_data import get_labels, load_split

HELD_OUT = ["Rodent", "Salty"]  # spelled as in the "word" column


def is_held_out(rows):
    """True for each row whose target word is held out, False otherwise."""
    return np.array([row["word"] in HELD_OUT for row in rows])


def main():
    """Experiment 2 for all four models. Returns the results for run_all.py."""
    splits = {name: load_split(name) for name in ["train", "dev", "test"]}

    # --- Rows: keep the 8 seen words for train and dev, collect all held-out rows for test ---
    train_rows = [row for row in splits["train"] if row["word"] not in HELD_OUT]
    dev_rows = [row for row in splits["dev"] if row["word"] not in HELD_OUT]
    test_rows = [row for name in ["train", "dev", "test"]
                 for row in splits[name] if row["word"] in HELD_OUT]
    print(f"Experiment 2: train {len(train_rows)}, dev {len(dev_rows)}, "
          f"test {len(test_rows)} (held-out words: {', '.join(HELD_OUT)})")

    # --- Baseline 0 and Baseline 1 (they only need the rows) ---
    results = [
        {"experiment": "Experiment 2", "model": "Baseline 0", **run_baseline_0("Experiment 2 Baseline 0", train_rows, dev_rows, test_rows)},
        {"experiment": "Experiment 2", "model": "Baseline 1", **run_baseline_1("Experiment 2 Baseline 1", train_rows, dev_rows, test_rows)},
    ]

    # --- Model 1 and Model 2: pick the matching rows out of the cached DistilBERT vectors ---
    # The vectors are in the same order as the split CSVs, so the same
    # True/False mask selects the same passages from both.
    for model, kind in [("Model 1", "target"), ("Model 2", "text")]:
        train_x = load_embeddings("train", kind)[~is_held_out(splits["train"])]  # ~ means "not"
        dev_x = load_embeddings("dev", kind)[~is_held_out(splits["dev"])]
        test_x = np.concatenate([load_embeddings(split, kind)[is_held_out(splits[split])]
                                 for split in ["train", "dev", "test"]])
        scores = run_embedding_model(f"Experiment 2 {model}",
                                     train_x, get_labels(train_rows),
                                     dev_x, get_labels(dev_rows),
                                     test_x, get_labels(test_rows))
        results.append({"experiment": "Experiment 2", "model": model, **scores})
    return results


if __name__ == "__main__":
    main()
