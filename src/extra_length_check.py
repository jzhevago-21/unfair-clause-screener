"""Extra look, added AFTER the test run: does clause length explain the distance result?

It uses validation clauses only and changes no method, choice or test result.
"""
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import EMBEDDINGS, RESULTS, distance_from_typical, load_split, load_vectors, words


def main():
    val = load_split("validation")
    y = val["flagged"].to_numpy()
    length = val["text"].map(lambda t: len(words(t))).to_numpy()
    rows = []
    for name in EMBEDDINGS:
        distance = distance_from_typical(load_vectors(name, "validation"), load_vectors(name, "train"))
        for shortest in (0, 10, 20, 30):
            keep = length >= shortest
            rows.append({"embedding": name, "clauses_with_at_least_this_many_words": shortest,
                         "clauses": int(keep.sum()), "flagged": int(y[keep].sum()),
                         "distance_auc": round(roc_auc_score(y[keep], distance[keep]), 4)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "extra_length_check.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
