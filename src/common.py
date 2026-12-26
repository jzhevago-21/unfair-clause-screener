"""Settings and small helper functions shared by every step."""
import re
from pathlib import Path

import numpy as np

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

DATASET = "coastalcph/lex_glue"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDINGS = ["word2vec", "minilm"]
K_CHOICES = [1, 5, 10, 20]
LABEL_SEPARATOR = " | "


def match_key(text):
    """Reduce a clause to lower-case letters and digits, so that two copies that
    differ only in case, spaces or punctuation get the same key."""
    return re.sub(r"[\W_]+", "", text.lower())


def words(text):
    """Split a clause into lower-case words for word2vec."""
    return re.findall(r"[^\W_]+", text.lower())


def unit(vectors):
    """Scale each row to length 1 (rows of zeros stay zeros)."""
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0)


def distance_from_typical(vectors, train_vectors):
    """1 minus cosine similarity to the average training clause. Uses no labels.
    Clauses are scaled to length 1 first, so each one counts equally in the average."""
    centre = unit(unit(train_vectors).mean(axis=0))
    return 1 - (unit(vectors) @ centre.T).ravel()


def closeness_to_unfair(vectors, flagged_train_vectors, k):
    """Mean cosine similarity to the k most similar flagged training clauses."""
    similarity = unit(vectors) @ unit(flagged_train_vectors).T
    return np.sort(similarity, axis=1)[:, -k:].mean(axis=1)


def embed_word2vec(texts, word_vectors):
    """Average the word vectors of the known words in each clause."""
    out = np.zeros((len(texts), word_vectors.vector_size))
    for i, text in enumerate(texts):
        known = [w for w in words(text) if w in word_vectors]
        if known:
            out[i] = np.mean([word_vectors[w] for w in known], axis=0)
    return out


def embed_minilm(texts, model):
    return model.encode(list(texts), batch_size=64, convert_to_numpy=True,
                        show_progress_bar=False)


def load_embedder(name):
    """Return a function that turns a list of clauses into vectors."""
    if name == "word2vec":
        from gensim.models import KeyedVectors
        vectors = KeyedVectors.load(str(MODELS / "word2vec.kv"))
        return lambda texts: embed_word2vec(texts, vectors)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(MODELS / "minilm"), device="cpu")
    return lambda texts: embed_minilm(texts, model)


def load_split(split):
    import pandas as pd
    return pd.read_parquet(DATA / f"{split}.parquet")


def load_vectors(name, split):
    return np.load(DATA / f"{name}_{split}.npy")
