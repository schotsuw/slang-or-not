"""
Baselines.
    Baseline 0: always predict the most frequent label.
    Baseline 1: TF-IDF (single words + word pairs) and logistic regression, tuned on dev.

Run from the project root (after python src/split_data.py):
    python src/baselines.py
"""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer  # turns texts into TF-IDF numbers

from classify import train_and_evaluate
from evaluate import evaluate
from load_data import get_labels, get_texts, load_split


def run_baseline_0(name, train_rows, dev_rows, test_rows):
    """Baseline 0: learn the most frequent label from train, then always predict it.
    Returns the test scores."""
    # Baseline 0 ignores the text. sklearn still expects one feature per row,
    # so we give every row a dummy feature [0].
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[0]] * len(train_rows), get_labels(train_rows))
    print(f"\n{name} always predicts:", model.predict([[0]])[0])

    evaluate(f"{name} dev", get_labels(dev_rows), model.predict([[0]] * len(dev_rows)))
    return evaluate(f"{name} test", get_labels(test_rows), model.predict([[0]] * len(test_rows)))


def run_baseline_1(name, train_rows, dev_rows, test_rows):
    """Baseline 1: TF-IDF features and logistic regression, tuned on dev. Returns the test scores."""
    # TF-IDF: turn each passage into a vector of word weights.
    # ngram_range=(1, 2): use single words ("salty") and word pairs ("so salty").
    # lowercase=True: "Salty" and "salty" count as the same word.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)

    # fit_transform: learn the vocabulary and word weights from TRAIN only,
    # then turn the training texts into vectors.
    train_x = vectorizer.fit_transform(get_texts(train_rows))

    # transform: turn dev and test into vectors using the TRAIN vocabulary.
    # We never fit on dev or test, so the model can't peek at them.
    dev_x = vectorizer.transform(get_texts(dev_rows))
    test_x = vectorizer.transform(get_texts(test_rows))

    # Logistic regression, tuned on dev (same function as Model 1 and Model 2).
    return train_and_evaluate(name, [0.1, 1, 10],
                              train_x, get_labels(train_rows),
                              dev_x, get_labels(dev_rows),
                              test_x, get_labels(test_rows))


def main():
    """Experiment 1 for Baseline 0 and Baseline 1: the normal split (all 10 words). Returns the results for run_all.py."""
    # The split is made once by split_data.py.
    train_rows = load_split("train")
    dev_rows = load_split("dev")
    test_rows = load_split("test")
    baseline_0_scores = run_baseline_0("Baseline 0", train_rows, dev_rows, test_rows)
    baseline_1_scores = run_baseline_1("Baseline 1", train_rows, dev_rows, test_rows)
    # {**a} copies the scores into the row, next to the experiment and model names.
    return [
        {"experiment": "Experiment 1", "model": "Baseline 0", **baseline_0_scores},
        {"experiment": "Experiment 1", "model": "Baseline 1", **baseline_1_scores},
    ]


if __name__ == "__main__":
    main()
