"""
Turn every passage into DistilBERT vectors, for Model 1 and Model 2.

DistilBERT is FROZEN: we never train it, we only read its outputs.
For each passage we keep two vectors of 768 numbers:
    Model 1 (target): the average of the vectors of the target word's tokens
    Model 2 (text):   the average of the vectors of all tokens in the passage

The vectors are saved in cache/ so DistilBERT only has to run once:
    cache/embeddings_{split}_target.npy   (Model 1)
    cache/embeddings_{split}_text.npy     (Model 2)
Row i of each file belongs to row i of data/train_dev_test/{split}.csv.

Run from the project root (after python src/split_data.py):
    python src/embed.py
"""

import time

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from find_target_word import find_target
from load_data import CACHE_DIR, load_split

MODEL_NAME = "distilbert-base-uncased"  # change this one line to try another BERT model


def get_device():
    """Pick the fastest device available: NVIDIA GPU, then Apple GPU, then CPU."""
    if torch.cuda.is_available():
        return "cuda"  # NVIDIA GPU (e.g. a Windows laptop)
    if torch.backends.mps.is_available():
        return "mps"   # Apple Silicon GPU
    return "cpu"


def embed_passage(text, word, tokenizer, model, device):
    """Return the Model 1 vector and the Model 2 vector (768 numbers each) for one passage."""

    # 1. Split the passage into tokens, e.g. "germ" -> "ge", "##rm".
    #    return_offsets_mapping=True also gives the (start, end) characters each
    #    token came from, which is how we find the target word's tokens.
    #    DistilBERT reads at most 512 tokens; our longest passage has 271,
    #    so no passage is ever cut short.
    encoded = tokenizer(text, truncation=True, max_length=512,
                        return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0]  # the model doesn't take offsets, so take them out

    # 2. Run DistilBERT. no_grad: we are not training, so skip the extra work.
    with torch.no_grad():
        outputs = model(**encoded.to(device))
    # One vector of 768 numbers per token, AFTER reading the whole passage.
    # [0] because we sent one passage. .cpu() brings the numbers back from the GPU.
    vectors = outputs.last_hidden_state[0].cpu()

    # 3. Model 2: average the vectors of all tokens except the first and last,
    #    which are the special [CLS] (start) and [SEP] (end) tokens.
    text_vector = vectors[1:-1].mean(dim=0)

    # 4. Model 1: average the vectors of the tokens that overlap the target word.
    span = find_target(text, word)
    if span is None:
        # The word is not in the passage (9 passages): use the Model 2 vector instead.
        return text_vector.numpy(), text_vector.numpy()
    start, end = span
    # A token belongs to the target if it starts before the target ends
    # and ends after the target starts.
    is_target = (offsets[:, 0] < end) & (offsets[:, 1] > start)
    target_vector = vectors[is_target].mean(dim=0)

    return target_vector.numpy(), text_vector.numpy()


def embed_split(name, tokenizer, model, device):
    """Compute and save the Model 1 and Model 2 vectors for one split (train, dev or test)."""
    target_vectors = []  # one Model 1 vector per passage
    text_vectors = []    # one Model 2 vector per passage
    for row in load_split(name):
        target_vector, text_vector = embed_passage(row["text"], row["word"], tokenizer, model, device)
        target_vectors.append(target_vector)
        text_vectors.append(text_vector)

    # Turn the lists into arrays of shape (number of passages, 768) and save them.
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(CACHE_DIR / f"embeddings_{name}_target.npy", np.array(target_vectors))
    np.save(CACHE_DIR / f"embeddings_{name}_text.npy", np.array(text_vectors))
    print(f"{name}: saved vectors for {len(target_vectors)} passages")


def main():
    torch.manual_seed(42)  # DistilBERT has no randomness when not training, but set it anyway
    device = get_device()
    print("Device:", device)
    transformers.logging.set_verbosity_error()  # hide the long model-loading report

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)  # downloaded the first time, then reused
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()  # evaluation mode: turns off dropout, so the outputs are always the same

    for name in ["train", "dev", "test"]:
        start_time = time.time()
        embed_split(name, tokenizer, model, device)
        print(f"  took {time.time() - start_time:.1f} s")


if __name__ == "__main__":
    main()
