"""Compute every score for one split, using the choices made on validation."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import (EMBEDDINGS, SEED, closeness_to_unfair, distance_from_typical, load_split,
                    load_vectors)

BASELINE = "tfidf_logistic"


def baseline_model(ngrams, min_df, C, class_weight):
    # C is how freely the model may fit the training data. scikit-learn now takes its inverse, alpha.
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, ngrams), min_df=min_df, sublinear_tf=True),
        LogisticRegression(alpha=1 / C, class_weight=class_weight, max_iter=5000, random_state=SEED))


def all_scores(split, choices):
    """Return {score name: one number per clause}. Higher always means 'more suspicious'."""
    train = load_split("train")
    flagged = train["flagged"].to_numpy()
    scores = {}
    for name in EMBEDDINGS:
        vectors, train_vectors = load_vectors(name, split), load_vectors(name, "train")
        scores[f"{name}_distance"] = distance_from_typical(vectors, train_vectors)
        scores[f"{name}_closeness"] = closeness_to_unfair(vectors, train_vectors[flagged],
                                                          choices["k"][name])
    model = baseline_model(**choices["baseline"]).fit(train["text"], flagged)
    scores[BASELINE] = model.predict_proba(load_split(split)["text"])[:, 1]
    return scores
