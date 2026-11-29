"""
Find the target word (e.g. "salty") inside a passage.

Model 1 needs to know WHERE the target word is, so it can take DistilBERT's
vector for exactly that word. This file returns the target's character
position: (start, end), so that text[start:end] is the target word.

Run from the project root to check how well it works on our data:
    python src/find_target_word.py
"""

import random
import re

from load_data import load_rows

# Word endings we allow after the target word: "climbers", "eating", "eaten".
# The CCOHA text is lemmatized ("she be go to eat"), so most targets appear
# in their base form and these endings are rarely needed.
ENDINGS = r"(s|es|ing|in|er|en)?"


def find_target(text, word):
    """
    Return (start, end) of the first occurrence of the target word in text,
    or None if the word is not in the text at all.

    We use the FIRST occurrence when the word appears more than once
    (694 of our 4,416 passages contain the target word more than once).
    """
    # Step 1: look for the word as a whole word, ignoring upper/lower case.
    # \b means "word boundary", so "germ" matches "germ" and "germs",
    # but NOT "German" or "germinate".
    whole_word = r"\b" + re.escape(word) + ENDINGS + r"\b"
    match = re.search(whole_word, text, flags=re.IGNORECASE)
    if match:
        return match.start(), match.end()

    # Step 2: some passages have words glued together with no space
    # (e.g. "fellasalty", "researcherschronic"). If the whole-word search
    # failed, look for the target letters anywhere, and keep only those letters.
    match = re.search(re.escape(word), text, flags=re.IGNORECASE)
    if match:
        return match.start(), match.end()

    # Step 3: the word is not in the passage at all.
    return None


def main():
    rows = load_rows()

    # Count how many passages we could not find the target word in.
    not_found = []
    for row in rows:
        if find_target(row["text"], row["word"]) is None:
            not_found.append(row)
    print(f"Target word not found in {len(not_found)} of {len(rows)} passages:")
    for row in not_found:
        print(f"  {row['instance_id']}  ({row['word']}, {row['register']})")

    # Show 10 random examples of what we found, with the target in [[ ]].
    # Only a short window around the target is printed (some passages are offensive).
    print("\n10 random examples:")
    random.seed(42)
    for row in random.sample(rows, 10):
        span = find_target(row["text"], row["word"])
        if span is None:
            continue
        start, end = span
        text = row["text"]
        left = text[max(0, start - 40):start]
        right = text[end:end + 40]
        print(f"  {row['register']:<10} ...{left}[[{text[start:end]}]]{right}...")


if __name__ == "__main__":
    main()
