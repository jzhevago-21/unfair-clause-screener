"""Step 2. Train word2vec, then turn every clause into numbers with both embeddings."""
import sys

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

from common import DATA, EMBEDDINGS, MODELS, SEED, load_embedder, load_split, words


def train_word2vec():
    # word2vec sees contract text only, never the unfairness labels.
    texts = list(pd.read_parquet(DATA / "ledgar_train.parquet")["text"]) + list(load_split("train")["text"])
    # One worker, because several at once would make the result differ between runs.
    model = Word2Vec([words(t) for t in texts], vector_size=200, window=5, min_count=3,
                     sg=1, negative=5, epochs=5, seed=SEED, workers=1)
    model.wv.save(str(MODELS / "word2vec.kv"))
    print(f"word2vec learned {len(model.wv)} words from {len(texts)} clauses")


def main():
    # Name one embedding to do only that one; the two can then run side by side.
    for name in sys.argv[1:] or EMBEDDINGS:
        if name == "word2vec":
            train_word2vec()
        embed = load_embedder(name)
        for split in ("train", "validation", "test"):
            vectors = embed(load_split(split)["text"])
            np.save(DATA / f"{name}_{split}.npy", vectors)
            empty = int((np.abs(vectors).sum(axis=1) == 0).sum())
            print(f"{name:9s} {split:10s} {vectors.shape}, clauses with no known words: {empty}")


if __name__ == "__main__":
    main()
