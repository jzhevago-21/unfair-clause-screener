"""Step 3. Make every choice using the validation split only, then freeze them."""
import itertools
import json

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (EMBEDDINGS, K_CHOICES, RESULTS, closeness_to_unfair, distance_from_typical,
                    load_split, load_vectors)
from scoring import baseline_model


def main():
    train, val = load_split("train"), load_split("validation")
    flagged, y = train["flagged"].to_numpy(), val["flagged"].to_numpy()
    rows = []

    def record(score, setting, values):
        rows.append({"score": score, "setting": json.dumps(setting),
                     "validation_auc": round(roc_auc_score(y, values), 6),
                     "validation_average_precision": round(average_precision_score(y, values), 6)})

    for name in EMBEDDINGS:
        train_vectors, val_vectors = load_vectors(name, "train"), load_vectors(name, "validation")
        record(f"{name}_distance", {}, distance_from_typical(val_vectors, train_vectors))
        for k in K_CHOICES:
            record(f"{name}_closeness", {"k": k},
                   closeness_to_unfair(val_vectors, train_vectors[flagged], k))

    grid = itertools.product([1, 2], [1, 2], [0.1, 1, 10, 100], [None, "balanced"])
    for ngrams, min_df, C, class_weight in grid:
        setting = {"ngrams": ngrams, "min_df": min_df, "C": C, "class_weight": class_weight}
        model = baseline_model(**setting).fit(train["text"], flagged)
        record("tfidf_logistic", setting, model.predict_proba(val["text"])[:, 1])

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "validation_tuning.csv", index=False)

    # The highest validation AUC wins; on a tie, the first (simplest) setting listed wins.
    best = table.loc[table.groupby("score")["validation_auc"].idxmax()].set_index("score")
    embedding_scores = best.drop(index="tfidf_logistic")
    choices = {
        "k": {n: json.loads(best.loc[f"{n}_closeness", "setting"])["k"] for n in EMBEDDINGS},
        "baseline": json.loads(best.loc["tfidf_logistic", "setting"]),
        "best_embedding_score": embedding_scores["validation_auc"].idxmax(),
    }
    (RESULTS / "choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    print(best.to_string())
    print(json.dumps(choices, indent=2))


if __name__ == "__main__":
    main()
