"""
Logistic regression, tuned on dev. Used by Baseline 1, Model 1 and Model 2.
    Model 1: the DistilBERT vector of the target word in context ("target")
    Model 2: the average DistilBERT vector of the whole passage ("text")

Run from the project root (after python src/embed.py) to get Model 1 and Model 2:
    python src/classify.py
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from evaluate import evaluate
from load_data import CACHE_DIR, get_labels, load_split


def load_embeddings(split, kind):
    """Load the vectors saved by embed.py. kind is "target" (Model 1) or "text" (Model 2).
    Row i belongs to row i of the split CSV."""
    return np.load(CACHE_DIR / f"embeddings_{split}_{kind}.npy")  # shape: (rows, 768)


def train_and_evaluate(name, c_values, train_x, train_labels, dev_x, dev_labels, test_x, test_labels):
    """
    Train logistic regression with every setting, keep the one with the best
    dev macro-F1, then score that one on dev and (once) on test.
    Returns the test scores.

    The *_x inputs have one row of numbers per passage (TF-IDF weights for Baseline 1,
    DistilBERT vectors for Model 1 and Model 2); the *_labels are "slang" / "non-slang".
    """
    best_f1 = -1           # best dev macro-F1 so far (-1 so the first try always wins)
    best_model = None      # the model that got best_f1
    best_settings = None   # its settings, e.g. (0.01, None)

    print(f"\n{name} tuning on dev:")
    for c in c_values:  # C: how strongly to regularize (smaller = simpler model)
        for class_weight in [None, "balanced"]:  # "balanced" gives the rarer slang class more weight
            model = LogisticRegression(
                C=c,
                class_weight=class_weight,
                max_iter=2000,    # allow enough steps for training to finish
                random_state=42,  # same result every run
            )
            model.fit(train_x, train_labels)  # train on the training set

            dev_predictions = model.predict(dev_x)  # predict the dev set
            dev_f1 = f1_score(dev_labels, dev_predictions,
                              average="macro", zero_division=0)  # our main metric
            print(f"C={c:<5} class_weight={str(class_weight):<8} dev macro-F1={dev_f1:.3f}")

            if dev_f1 > best_f1:  # better than the best so far? remember it
                best_f1 = dev_f1
                best_model = model
                best_settings = (c, class_weight)

    print(f"\nBest on dev: C={best_settings[0]}, class_weight={best_settings[1]} "
          f"(dev macro-F1 {best_f1:.3f})")

    # Final scores with the best settings. Test is used only here, once.
    evaluate(f"{name} dev", dev_labels, best_model.predict(dev_x))
    return evaluate(f"{name} test", test_labels, best_model.predict(test_x))


def run_embedding_model(name, train_x, train_labels, dev_x, dev_labels, test_x, test_labels):
    """Model 1 or Model 2: standardize the DistilBERT vectors, then logistic regression tuned on dev.
    Returns the test scores."""
    # Standardize: give each of the 768 numbers mean 0 and spread 1, which helps
    # logistic regression train well. Learned from TRAIN only, then applied to dev and test.
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    dev_x = scaler.transform(dev_x)
    test_x = scaler.transform(test_x)

    return train_and_evaluate(name, [0.01, 0.1, 1, 10],
                              train_x, train_labels, dev_x, dev_labels, test_x, test_labels)


def main():
    """Experiment 1 for Model 1 and Model 2: the normal split (all 10 words). Returns the results for run_all.py."""
    train_labels = get_labels(load_split("train"))
    dev_labels = get_labels(load_split("dev"))
    test_labels = get_labels(load_split("test"))

    results = []
    for model, kind in [("Model 1", "target"), ("Model 2", "text")]:
        scores = run_embedding_model(model,
                                     load_embeddings("train", kind), train_labels,
                                     load_embeddings("dev", kind), dev_labels,
                                     load_embeddings("test", kind), test_labels)
        results.append({"experiment": "Experiment 1", "model": model, **scores})
    return results


if __name__ == "__main__":
    main()
