"""
Helper functions for finding the target word in a passage and extracting
frozen DistilBERT embeddings for Model 1 (target word) and Model 2 (whole passage).
"""

import re

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"

# Simple word endings allowed after the target word (e.g. "climbers", "eating", "eaten").
WORD_ENDINGS = r"(s|es|ing|in|er|en)?"


def find_target_word(text, word):
    """
    Find the first occurrence of the target word inside a passage.
    Returns (start, end) character positions so text[start:end] is the word,
    or None if the word does not appear in the passage.
    """
    # Step 1: search for the whole word (ignoring upper/lower case).
    # \b means word boundary, so "germ" matches "germs" but NOT "germinate".
    pattern = r"\b" + re.escape(word) + WORD_ENDINGS + r"\b"
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if match is not None:
        return match.start(), match.end()

    # Step 2: fallback for rare typos where two words are glued together (e.g. "fellasalty").
    match = re.search(re.escape(word), text, flags=re.IGNORECASE)
    if match is not None:
        return match.start(), match.end()

    # Step 3: target word not found in this passage.
    return None


def get_device():
    """Pick the fastest available device: NVIDIA GPU, Apple Silicon GPU, or CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_distilbert(device):
    """Load pretrained DistilBERT tokenizer and model in frozen evaluation mode."""
    torch.manual_seed(42)
    transformers.logging.set_verbosity_error()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()  # evaluation mode turns off dropout so outputs are deterministic
    return tokenizer, model


def get_passage_vectors(text, word, tokenizer, model, device):
    """
    Run frozen DistilBERT on one passage and return two 768-number vectors:
      1. target_vector (Model 1): average vector of the target word's tokens
      2. text_vector   (Model 2): average vector of all tokens in the passage
    """
    # 1. Tokenize the passage. return_offsets_mapping=True tells us the (start, end)
    #    character positions for every token, so we know which tokens belong to the target word.
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=512,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    # Remove offset_mapping before passing inputs to DistilBERT (the model does not use it).
    offsets = encoded.pop("offset_mapping")[0].tolist()

    # Move tokenized inputs to the chosen device (GPU or CPU).
    model_inputs = {}
    for key in encoded:
        model_inputs[key] = encoded[key].to(device)

    # 2. Run DistilBERT without computing gradients (frozen model, no training).
    with torch.no_grad():
        outputs = model(**model_inputs)

    # token_vectors has shape (num_tokens, 768): one contextual vector per token.
    token_vectors = outputs.last_hidden_state[0].cpu().numpy()

    # 3. Model 2 (whole passage): average all tokens except [CLS] (first) and [SEP] (last).
    text_vector = token_vectors[1:-1].mean(axis=0)

    # 4. Model 1 (target word): find the target word's character span and average its tokens.
    span = find_target_word(text, word)
    if span is None:
        # Rare fallback (9 of 4,416 passages where target is missing): use whole-passage vector.
        return text_vector, text_vector

    start, end = span
    target_token_vectors = []
    for i in range(len(offsets)):
        token_start, token_end = offsets[i]
        # Skip special tokens [CLS] and [SEP], whose character span is (0, 0).
        if token_start == 0 and token_end == 0:
            continue
        # Keep any token whose character span overlaps with the target word.
        if token_start < end and token_end > start:
            target_token_vectors.append(token_vectors[i])

    if len(target_token_vectors) == 0:
        return text_vector, text_vector

    target_vector = np.mean(target_token_vectors, axis=0)
    return target_vector, text_vector


def extract_embeddings(rows, tokenizer, model, device):
    """
    Extract Model 1 (target word) and Model 2 (whole passage) vectors for a list of rows.
    Returns two NumPy arrays, each of shape (num_rows, 768).
    """
    target_vectors = []
    text_vectors = []

    for row in rows:
        target_vec, text_vec = get_passage_vectors(
            row["text"], row["word"], tokenizer, model, device
        )
        target_vectors.append(target_vec)
        text_vectors.append(text_vec)

    return np.array(target_vectors), np.array(text_vectors)
