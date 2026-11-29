"""
Logistic regression, tuned on dev. Used by B1, M1 and M2.
    M1: the DistilBERT vector of the target word in context ("target")
    M2: the average DistilBERT vector of the whole passage ("text")

Run from the project root (after python src/embed.py) to get M1 and M2:
    python src/classify.py
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from evaluate import evaluate
from load_data import CACHE_DIR, get_labels, load_split


def train_and_evaluate(model_name, c_values, train_x, dev_x, test_x):
    """
    Train logistic regression with every setting, keep the one with the best
    dev macro-F1, then score that one on dev and (once) on test.

    train_x, dev_x, test_x: one row of numbers per passage
    (TF-IDF weights for B1, DistilBERT vectors for M1 and M2).
    """
    train_labels = get_labels(load_split("train"))  # "slang" / "non-slang" per passage
    dev_labels = get_labels(load_split("dev"))
    test_labels = get_labels(load_split("test"))

    best_f1 = -1           # best dev macro-F1 so far (-1 so the first try always wins)
    best_model = None      # the model that got best_f1
    best_settings = None   # its settings, e.g. (0.01, None)

    print(f"\n{model_name} tuning on dev:")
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
    evaluate(f"{model_name} dev", dev_labels, best_model.predict(dev_x))
    evaluate(f"{model_name} test", test_labels, best_model.predict(test_x))


def run_embedding_model(model_name, kind):
    """M1 (kind="target") or M2 (kind="text"): logistic regression on DistilBERT vectors."""
    # Load the vectors saved by embed.py. Row i belongs to row i of the split CSV.
    train_x = np.load(CACHE_DIR / f"embeddings_train_{kind}.npy")  # shape: (3091, 768)
    dev_x = np.load(CACHE_DIR / f"embeddings_dev_{kind}.npy")
    test_x = np.load(CACHE_DIR / f"embeddings_test_{kind}.npy")

    # Standardize: give each of the 768 numbers mean 0 and spread 1, which helps
    # logistic regression train well. Learned from TRAIN only, then applied to dev and test.
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    dev_x = scaler.transform(dev_x)
    test_x = scaler.transform(test_x)

    train_and_evaluate(model_name, [0.01, 0.1, 1, 10], train_x, dev_x, test_x)


if __name__ == "__main__":
    run_embedding_model("M1 (target word)", "target")
    run_embedding_model("M2 (whole text)", "text")
