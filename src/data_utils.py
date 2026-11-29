"""
Helper functions for loading the SlangTrack dataset, creating train/dev/test splits,
and printing evaluation metrics (following the same style as Assignments 2 and 3).
"""

import csv
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

# Project folder paths (built from this file's location so they work on Mac, Windows, and Linux).
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_FILE = PROJECT_DIR / "data" / "raw" / "SlangTrack_ST_SlangDetection_public.csv"
SPLIT_DIR = PROJECT_DIR / "data" / "train_dev_test"
RESULTS_DIR = PROJECT_DIR / "results"

LABELS = ["non-slang", "slang"]


def load_csv(file_path):
    """Read a CSV file and return a list of dictionaries (one dict per row)."""
    with open(file_path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_ccoha_rows():
    """
    Load the raw SlangTrack CSV and keep only rows that have text.
    The public CSV has 12,712 rows, but the 8,296 Twitter rows have no text.
    Only the 4,416 CCOHA passages (books and magazines, 1980-2010) have text.
    """
    all_rows = load_csv(RAW_DATA_FILE)
    rows_with_text = []
    for row in all_rows:
        if row["text"].strip() != "":
            rows_with_text.append(row)
    return rows_with_text


def save_csv(file_path, rows):
    """Save a list of dictionaries to a CSV file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_and_save_splits():
    """
    Split the 4,416 passages into 70% train, 15% dev, and 15% test.
    We stratify by (target word + label) so every split gets the same mix
    of words and slang/non-slang labels.
    """
    rows = load_ccoha_rows()

    # Build one group label per row, e.g. "Salty_slang" or "Salty_non-slang".
    strata = []
    for row in rows:
        strata.append(row["word"] + "_" + row["register"])

    # First split: 70% train, 30% remaining.
    train_rows, remaining_rows, _, remaining_strata = train_test_split(
        rows, strata, test_size=0.30, random_state=42, stratify=strata
    )

    # Second split: cut the remaining 30% in half -> 15% dev, 15% test.
    dev_rows, test_rows = train_test_split(
        remaining_rows, test_size=0.50, random_state=42, stratify=remaining_strata
    )

    save_csv(SPLIT_DIR / "train.csv", train_rows)
    save_csv(SPLIT_DIR / "dev.csv", dev_rows)
    save_csv(SPLIT_DIR / "test.csv", test_rows)
    return train_rows, dev_rows, test_rows


def load_split(split_name):
    """Load one saved split: 'train', 'dev', or 'test'."""
    split_path = SPLIT_DIR / f"{split_name}.csv"
    if not split_path.exists():
        make_and_save_splits()
    return load_csv(split_path)


def get_texts_and_labels(rows):
    """Pull out the list of texts and list of labels ('slang' or 'non-slang')."""
    texts = []
    labels = []
    for row in rows:
        texts.append(row["text"])
        labels.append(row["register"])
    return texts, labels


def get_results(gold_labels, predicted_labels):
    """
    Compute macro-averaged Precision, Recall, F1, Accuracy, and slang-class P/R/F1.
    Uses the same sklearn metric functions as Assignments 2 and 3.
    """
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        gold_labels, predicted_labels, labels=LABELS, average="macro", zero_division=0
    )
    slang_p, slang_r, slang_f1, _ = precision_recall_fscore_support(
        gold_labels, predicted_labels, labels=["slang"], zero_division=0
    )
    acc = accuracy_score(gold_labels, predicted_labels)

    return {
        "n": len(gold_labels),
        "macro_precision": round(float(macro_p), 3),
        "macro_recall": round(float(macro_r), 3),
        "macro_f1": round(float(macro_f1), 3),
        "accuracy": round(float(acc), 3),
        "slang_precision": round(float(slang_p[0]), 3),
        "slang_recall": round(float(slang_r[0]), 3),
        "slang_f1": round(float(slang_f1[0]), 3),
    }


def print_results(name, gold_labels, predicted_labels):
    """Print evaluation metrics and confusion matrix, and return the score dictionary."""
    scores = get_results(gold_labels, predicted_labels)

    print(f"\n=== {name} (n={scores['n']}) ===")
    print(f"Macro-F1: {scores['macro_f1']:.3f}   (main metric)")
    print(f"Accuracy: {scores['accuracy']:.3f}")
    print(
        classification_report(
            gold_labels, predicted_labels, labels=LABELS, zero_division=0, digits=3
        )
    )
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(gold_labels, predicted_labels, labels=LABELS))

    return scores
