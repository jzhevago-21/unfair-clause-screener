"""Step 4. Score the test split with the frozen choices.

It refuses to run unless the code and the choices are already committed to git, so
nothing can be adjusted after seeing test results without leaving a trace.
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import LABEL_SEPARATOR, RESULTS, ROOT, SEED, load_split
from scoring import BASELINE, all_scores

RESAMPLES = 2000
SMALL = 30
TOP = 100


def require_committed():
    frozen = ["src", "results/choices.json"]
    status = subprocess.run(["git", "status", "--porcelain", "--", *frozen], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout
    if status.strip():
        sys.exit("Stopped: commit these before running the test split.\n" + status)


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return round(low, 4), round(high, 4)


def resampled_auc(positive, negative, positive_counts, negative_counts):
    """AUC of each bootstrap resample. A count says how often a clause was drawn.
    AUC is the share of (positive, negative) pairs where the positive scores higher."""
    wins = (positive[:, None] > negative) + 0.5 * (positive[:, None] == negative)
    total = positive_counts.sum(axis=1) * negative_counts.sum(axis=1)
    return ((positive_counts @ wins) * negative_counts).sum(axis=1) / total


def evaluate(df, scores, best):
    """Return the overall, comparison and per-category tables."""
    y = df["flagged"].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=RESAMPLES).astype(float)
    boot = {name: resampled_auc(s[y], s[~y], draws[:, y], draws[:, ~y]) for name, s in scores.items()}
    top = {name: np.argsort(-s, kind="stable")[:TOP] for name, s in scores.items()}

    overall = []
    for name, s in scores.items():
        low, high = interval(boot[name])
        overall.append({"score": name, "auc": round(roc_auc_score(y, s), 4),
                        "auc_low": low, "auc_high": high,
                        "average_precision": round(average_precision_score(y, s), 4),
                        f"flagged_in_top_{TOP}": int(y[top[name]].sum()),
                        "clauses": len(y), "flagged": int(y.sum()),
                        "flagged_share": round(y.mean(), 4)})

    comparisons = []
    for a, b in [("word2vec_closeness", "word2vec_distance"), ("minilm_closeness", "minilm_distance"),
                 ("minilm_closeness", "word2vec_closeness"), (BASELINE, best)]:
        low, high = interval(boot[a] - boot[b])
        comparisons.append({"first": a, "second": b,
                            "auc_difference": round(roc_auc_score(y, scores[a]) - roc_auc_score(y, scores[b]), 4),
                            "difference_low": low, "difference_high": high})

    # Each category's clauses are compared with all unflagged clauses.
    names = json.loads((RESULTS / "label_names.json").read_text())
    labels = df["labels"].map(lambda s: set(s.split(LABEL_SEPARATOR)))
    negatives = np.flatnonzero(~y)
    categories = []
    for category in names:
        positives = np.flatnonzero(labels.map(lambda s: category in s))
        n = len(positives)
        for name, s in scores.items():
            row = {"category": category, "clauses": n, "score": name}
            if n:
                truth = np.r_[np.ones(n), np.zeros(len(negatives))]
                row["auc"] = round(roc_auc_score(truth, np.r_[s[positives], s[negatives]]), 4)
                draws_p = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES).astype(float)
                draws_n = rng.multinomial(len(negatives), np.full(len(negatives), 1 / len(negatives)),
                                          size=RESAMPLES).astype(float)
                row["auc_low"], row["auc_high"] = interval(
                    resampled_auc(s[positives], s[negatives], draws_p, draws_n))
                row[f"in_top_{TOP}"] = len(set(positives) & set(top[name]))
            row["warning"] = f"fewer than {SMALL} clauses, treat as a rough hint" if n < SMALL else ""
            categories.append(row)
    return pd.DataFrame(overall), pd.DataFrame(comparisons), pd.DataFrame(categories)


def main():
    require_committed()
    choices = json.loads((RESULTS / "choices.json").read_text())
    df = load_split("test")
    scores = all_scores("test", choices)
    overall, comparisons, categories = evaluate(df, scores, choices["best_embedding_score"])

    overall.to_csv(RESULTS / "test_overall.csv", index=False)
    comparisons.to_csv(RESULTS / "test_comparisons.csv", index=False)
    categories.to_csv(RESULTS / "test_by_category.csv", index=False)
    per_clause = df[["row", "text", "labels", "flagged"]].assign(
        **{name: np.round(s, 6) for name, s in scores.items()})
    per_clause.to_csv(RESULTS / "test_scores.csv", index=False)
    print(overall.to_string(index=False))
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
