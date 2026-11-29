"""
Run the whole project from scratch and save the results.

Run from the project root:
    python src/run_all.py

Steps: make the split, compute the DistilBERT vectors, run Experiment 1
(Baseline 0, Baseline 1, Model 1, Model 2) and Experiment 2 (the same four
models on held-out words). Takes about 1 minute.

Saved in results/:
    scores.csv   test scores of every model in Experiment 1 and 2
    timing.csv   seconds taken by each step, the total, and the device used
"""

import time

import baselines
import classify
import embed
import heldout_words
import split_data
from evaluate import save_csv


def main():
    total_start = time.time()

    # Each step is the main() function of another file. The steps that train
    # models return their test scores; the other steps return None.
    steps = [
        ("split data", split_data.main),
        ("DistilBERT embeddings", embed.main),
        ("Experiment 1: Baseline 0 and Baseline 1", baselines.main),
        ("Experiment 1: Model 1 and Model 2", classify.main),
        ("Experiment 2: held-out words, all models", heldout_words.main),
    ]

    all_scores = []  # one row per experiment and model
    timing = []      # one row per step
    for step_name, step_function in steps:
        print(f"\n########## {step_name} ##########")
        start = time.time()
        scores = step_function()
        if scores:  # None for the steps that don't train models
            all_scores.extend(scores)
        timing.append({"step": step_name, "seconds": round(time.time() - start, 1)})

    total_seconds = round(time.time() - total_start, 1)
    timing.append({"step": "TOTAL", "seconds": total_seconds})
    timing.append({"step": "device", "seconds": embed.get_device()})  # cuda, mps or cpu

    print("\n########## saving results ##########")
    save_csv("scores.csv", all_scores)
    save_csv("timing.csv", timing)
    print(f"\nDone in {total_seconds} s ({total_seconds / 60:.1f} minutes).")


if __name__ == "__main__":
    main()
